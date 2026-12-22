import torch
import torch.nn as nn
import torch.nn.functional as F
import numbers
from einops import rearrange
import math
from importlib import import_module


def make_model(opt):
    # Extracting model configuration directly from the opt dictionary without defaults
    model_config = {
        'inp_channels': opt['n_colors'],
        'out_channels': opt['n_colors'],
        'dim': opt['dim'],
        'Enc_blocks': opt['Enc_blocks'],
        'Middle_blocks': opt['Middle_blocks'],
        'Dec_blocks': opt['Dec_blocks'],
        'num_refinement_blocks': opt.get('num_refinement_blocks', 1),
        'ffn_expansion_factor': opt.get('ffn_expansion_factor', 1),
        'bias': opt.get('bias', False),
        'LayerNorm_type': opt.get('LayerNorm_type', 'WithBias'),
        'num_heads_blks': opt.get('num_heads_blks', [1,2,4,8]),
        'encoder1_attn_type1': opt['encoder1_attn_type1'],
        'encoder1_attn_type2': opt['encoder1_attn_type2'],
        'encoder2_attn_type1': opt['encoder2_attn_type1'],
        'encoder2_attn_type2': opt['encoder2_attn_type2'],
        'encoder3_attn_type1': opt['encoder3_attn_type1'],
        'encoder3_attn_type2': opt['encoder3_attn_type2'],
        'decoder1_attn_type1': opt['decoder1_attn_type1'],
        'decoder1_attn_type2': opt['decoder1_attn_type2'],
        'decoder2_attn_type1': opt['decoder2_attn_type1'],
        'decoder2_attn_type2': opt['decoder2_attn_type2'],
        'decoder3_attn_type1': opt['decoder3_attn_type1'],
        'decoder3_attn_type2': opt['decoder3_attn_type2'],
        'encoder1_ffw_type': opt['encoder1_ffw_type'],
        'encoder2_ffw_type': opt['encoder2_ffw_type'],
        'encoder3_ffw_type': opt['encoder3_ffw_type'],
        'decoder1_ffw_type': opt['decoder1_ffw_type'],
        'decoder2_ffw_type': opt['decoder2_ffw_type'],
        'decoder3_ffw_type': opt['decoder3_ffw_type'],
        'latent_attn_type1': opt['latent_attn_type1'],
        'latent_attn_type2': opt['latent_attn_type2'],
        'latent_attn_type3': opt['latent_attn_type3'],
        'latent_ffw_type': opt['latent_ffw_type'],
        'refinement_attn_type1': opt['refinement_attn_type1'],
        'refinement_attn_type2': opt['refinement_attn_type2'],
        'refinement_ffw_type': opt['refinement_ffw_type'],
        'use_both_input': opt['use_both_input'],
        'num_frames_tocache': opt.get('num_frames_tocache', 1),
        'num_heads': opt.get('num_heads', [1, 1, 1, 1]),
        'topk': opt.get('topk', None),
        'local_range': opt.get('local_range', None)
    }
    return CausalDesnowNet(**model_config)


def create_video_model(opt):
    module = import_module('basicsr.models.archs.desnow_arch')
    model = module.make_model(opt)
    return model

def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')

def to_4d(x,h,w):
    return rearrange(x, 'b (h w) c -> b c h w',h=h,w=w)

class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma+1e-5) * self.weight

class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma+1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type =='BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)

    
def clipped_softmax(tensor, dim=-1):
    """
    Computes a softmax over the specified dimension while ignoring zero elements in the tensor.
    """
    # Create a mask for zero elements
    zero_mask = tensor == 0
    
    # Apply the mask to ignore zero elements in the softmax computation
    # Set zero elements to `-inf` so that they become 0 after softmax
    masked_tensor = tensor.masked_fill(zero_mask, float('-inf'))
    
    # Compute softmax on the modified tensor
    softmaxed = F.softmax(masked_tensor, dim=dim)
    
    # Zero out `-inf` elements (which are now 0 due to softmax) if any original zeros existed
    softmaxed = softmaxed.masked_fill(zero_mask, 0)
    
    non_zero_softmaxed_sum = softmaxed.sum(dim=dim, keepdim=True)
    normalized_softmaxed = softmaxed / non_zero_softmaxed_sum
    
    return normalized_softmaxed
    
##########################################################################
## Resizing modules
class Downsample(nn.Module):
    def __init__(self, n_feat):
        super(Downsample, self).__init__()

        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat//2, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelUnshuffle(2))

    def forward(self, x):
        return self.body(x)

class Upsample(nn.Module):
    def __init__(self, n_feat):
        super(Upsample, self).__init__()

        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat*2, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelShuffle(2))

    def forward(self, x):
        return self.body(x)


##########################################################################
# Gated Feed-Forward Network similar to Restormer paper
class GatedFeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(GatedFeedForward, self).__init__()

        hidden_features = int(dim*ffn_expansion_factor)

        self.project_in = nn.Conv2d(dim, hidden_features*2, kernel_size=1, bias=bias)

        self.dwconv = nn.Conv2d(hidden_features*2, hidden_features*2, 
                                kernel_size=3, stride=1, 
                                padding=1, groups=hidden_features*2, bias=bias)

        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x

# Feed_Forward Network
class FeedForward(nn.Module):
    def __init__(self, c, FFN_Expand=2, drop_out_rate=0.):
        super(FeedForward, self).__init__()

        ffn_channel = FFN_Expand * c
        self.conv4 = nn.Conv2d(in_channels=c, 
                               out_channels=ffn_channel, 
                               kernel_size=1, 
                               padding=0, 
                               stride=1, 
                               groups=1, 
                               bias=True)
        self.conv5 = nn.Conv2d(in_channels=ffn_channel, 
                               out_channels=c, 
                               kernel_size=1, 
                               padding=0, 
                               stride=1, 
                               groups=1, 
                               bias=True)
        self.dropout2 = nn.Dropout(drop_out_rate) if drop_out_rate > 0. else nn.Identity()

        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)

    def forward(self, inp):
        x = self.conv4(inp)
        x = F.gelu(x)
        x = self.conv5(x)
        x = self.dropout2(x)

        return x * self.gamma



##########################################################################
## History based Attentions

class FrameHistoryRouter(nn.Module):
    def __init__(self, dim, num_heads, bias, num_frames_tocache=1):
        """
        Initializes the FrameHistoryRouter module.

        Args:
            dim (int): The input dimension.
            num_heads (int): Number of attention heads.
            bias (bool): Whether to use bias in convolution layers.
            num_frames_tocache (int): Number of frames to cache for attention computation.
        """
        super(FrameHistoryRouter, self).__init__()
        self.dim = dim
        self.bias = bias

        self.num_heads= num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(dim, dim*3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim*3, dim*3, kernel_size=3, stride=1, padding=1, groups=dim*3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

        self.num_frames_tocache = num_frames_tocache
        
        
    def forward(self, x, k_cached=None, v_cached=None):
        """
        Forward pass of the FrameHistoryRouter.
        Given teh history states, it aggregates critical features for the restoration of the input frame

        Args:
            x (Tensor): Input tensor of shape (batch, channels, height, width).
            k_cached (Tensor, optional): Cached key tensor from previous frames.
            v_cached (Tensor, optional): Cached value tensor from previous frames.

        Returns:
            Tuple: Output tensor, and updated cached key and value tensors.
        """
        b, c, h, w = x.shape

        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)   
        
        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        # Concatenate cached key and value tensors if provided
        # Keys and values are concatenated with historical (cached) frames
        # This allows the attention mechanism to consider both the current and past frames.
        if k_cached is not None and v_cached is not None:
            k = torch.cat([k_cached, k], dim=2)
            v = torch.cat([v_cached, v], dim=2)
        
        # Calculating Attention scores
        # Query is from the current frame, while key and value are from both current and cached frames
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = (attn @ v)
        
        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)

        out = self.project_out(out)
        num_cache_to_keep = int(self.num_frames_tocache*c/self.num_heads)
        return out, k[:, :, -num_cache_to_keep:, :], v[:, :, -num_cache_to_keep:, :]
    
class StateAlignBlock(nn.Module):
    def __init__(self, dim, num_heads, bias, num_frames_tocache, Scale_patchsize=1, plot_attn=False):
        """
        Initializes the StateAlignBlock module.
        
        Args:
            dim (int): The input dimension.
            num_heads (int): Number of attention heads.
            bias (bool): Whether to use bias in convolution layers.
            num_frames_tocache (int): Number of frames to cache for attention computation.
            Scale_patchsize (int): Scale patch size for windowing.
            plot_attn (bool): Whether to plot attention (used for visualization/debugging).
        """
        super(StateAlignBlock, self).__init__()
        self.num_heads= num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qk = nn.Conv2d(dim, dim*2, kernel_size=1, bias=bias)
        self.qk_dwconv = nn.Conv2d(dim*2, dim*2, kernel_size=3, stride=1, padding=1, groups=dim*2, bias=bias)

        self.v = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.v_dwconv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim*1, bias=bias)

        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.num_frames_tocache = num_frames_tocache 
        self.window_size = 2 * Scale_patchsize

    def zero_out_non_top_k(self, attn_matrix, k):
        """
        Zero out all but the top-k values in the attention matrix.
        
        Args:
            attn_matrix (Tensor): The attention matrix.
            k (int): Number of top elements to keep.
            
        Returns:
            Tensor: The modified attention matrix with only top-k values.
        """

        # Step 1: Get the top-k values and their indices for the last dimension
        a, n, b, c, c = attn_matrix.shape 
        _, topk_indices = torch.topk(attn_matrix, k=k, dim=-1)

        # Step 2: Create a mask of zeros
        mask = torch.zeros_like(attn_matrix)

        # Use these indices with scatter_ to update the mask. This time correctly broadcasting
        mask.scatter_(dim=-1, index=topk_indices, value=1)

        return attn_matrix * mask

    
    def positionalencoding2d(self, d_model, height, width):
        """
        Generates a 2D positional encoding for attention mechanism.
        
        Args:
            d_model (int): The dimension of the model.
            height (int): Height of the position encoding grid.
            width (int): Width of the position encoding grid.
            
        Returns:
            Tensor: A 2D positional encoding matrix of shape (d_model, height, width).
        """
        if d_model % 4 != 0:
            raise ValueError("Cannot use sin/cos positional encoding with "
                            "odd dimension (got dim={:d})".format(d_model))
        pe = torch.zeros(d_model, height, width)
        # Each dimension use half of d_model
        d_model = int(d_model / 2)
        div_term = torch.exp(torch.arange(0., d_model, 2) *
                            -(math.log(10000.0) / d_model))
        pos_w = torch.arange(0., width).unsqueeze(1)
        pos_h = torch.arange(0., height).unsqueeze(1)
        pe[0:d_model:2, :, :] = torch.sin(pos_w * div_term).transpose(0, 1).unsqueeze(1).repeat(1, height, 1)
        pe[1:d_model:2, :, :] = torch.cos(pos_w * div_term).transpose(0, 1).unsqueeze(1).repeat(1, height, 1)
        pe[d_model::2, :, :] = torch.sin(pos_h * div_term).transpose(0, 1).unsqueeze(2).repeat(1, 1, width)
        pe[d_model + 1::2, :, :] = torch.cos(pos_h * div_term).transpose(0, 1).unsqueeze(2).repeat(1, 1, width)

        return pe
        
    def create_local_attention_mask(self, h, w, n):
        """
        Creates a local attention mask So that every patch can only attend to neighboring patches.

        Args:
            h (int): Height of the attention mask.
            w (int): Width of the attention mask.
            n (int): Local attention range.

        Returns:
            Tensor: A binary mask tensor that determines the local attention scope.
        """
        y_coords, x_coords = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
        coords = torch.stack([y_coords, x_coords], dim=-1).view(-1, 2)  # Shape: (hw, 2)
        distances = torch.cdist(coords.float(), coords.float(), p=1)  # Using L1 distance
        mask = distances <= n
        return mask
    
    def forward(self, x, k_cached=None, v_cached=None):
        """
        Forward pass of the StateAlignBlock, which aligns the History states, Cached K,V of previous frames,
        with the current frame.

        Args:
            x (Tensor): Input tensor of shape (batch, channels, height, width).
            k_cached (Tensor, optional): Cached key tensor.
            v_cached (Tensor, optional): Cached value tensor.

        Returns:
            Tuple: Output tensor and cached key, value tensors.
        """
        b, c, h, w = x.shape
        head_dim = c//self.num_heads
        
        pos = self.positionalencoding2d(c, h, w)
        x_qk = x + pos.to(x.device)
        

        qk = self.qk_dwconv(self.qk(x_qk))
        q, k = qk.chunk(2, dim=1)   
        v = self.v_dwconv(self.v(x))

        H = int(q.shape[2] / self.window_size)
        W = int(q.shape[3] / self.window_size)
        
        # Rearrange inputs into windows and split into multiple heads in one step
        q = rearrange(q, 'b (h_head d) (p1 h) (p2 w) -> b 1 h_head (h w) (p1 p2 d)', 
                      h_head=self.num_heads, p1=self.window_size, p2=self.window_size, d=head_dim)
        k = rearrange(k, 'b (h_head d) (p1 h) (p2 w) -> b 1 h_head (h w) (p1 p2 d)', 
                      h_head=self.num_heads, p1=self.window_size, p2=self.window_size, d=head_dim)
        v = rearrange(v, 'b (h_head d) (p1 h) (p2 w) -> b 1 h_head (h w) (p1 p2 d)', 
                      h_head=self.num_heads, p1=self.window_size, p2=self.window_size, d=head_dim)

        
        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        # Concatenate cached k and v if they exist, Updating the History states with the current frame
        if k_cached is not None and v_cached is not None:
            k = torch.cat([k_cached, k], dim=1)
            v = torch.cat([v_cached, v], dim=1)


        curr_num_frames = k.shape[1]
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.temperature

        # Create local attention mask
        mask = self.create_local_attention_mask(H, W, 4)
        mask = mask.unsqueeze(0).unsqueeze(0).unsqueeze(0)
        mask = mask.to(attn.device)
        attn1 = mask * attn

        # Zero out non-top-k attention scores
        attn2 = self.zero_out_non_top_k(attn, 5)

        # Combine the two attention mechanisms(Top-k attention score and attending to neighboring patches) and apply softmax
        attn = (attn1 + attn2)/2
        attn = clipped_softmax(attn)

        del q
        out = torch.matmul(attn, v)
        del attn

        out = rearrange(out, 'b curr_num_frames h_head (h w) (p1 p2 d) -> (b curr_num_frames) (h_head d) (p1 h) (p2 w)',
                h_head=self.num_heads, p1=self.window_size, p2=self.window_size,
                h=h//self.window_size, w=w//self.window_size, d=head_dim)

        out = self.project_out(out)
        out = rearrange(out, '(b curr_num_frames) c h w -> b curr_num_frames c h w',
                        b=b, curr_num_frames=curr_num_frames)

        return out, k[:, -self.num_frames_tocache:, :, :, :], v[:, -self.num_frames_tocache:, :, :, :]

class CausalHistoryModel(nn.Module):
    def __init__(self, dim, num_heads, bias, scale_patchsize, num_frames_tocache=1):
        super(CausalHistoryModel, self).__init__()

        #SAB
        self.spatial_aligner = StateAlignBlock(dim, num_heads, bias, num_frames_tocache, Scale_patchsize=scale_patchsize)

        #FHR
        self.ChanAttn = FrameHistoryRouter(dim, num_heads, bias)


        self.kv = nn.Conv2d(dim, dim*2, kernel_size=1, bias=bias)
        self.kv_dwconv = nn.Conv2d(dim*2, dim*2, kernel_size=3, stride=1, padding=1, groups=dim*2, bias=bias)
        self.num_heads = num_heads
        
    def forward(self, x, k_cached=None, v_cached=None):
        """
        Forward pass of the CausalHistoryModel.
        MotionCompensatedHistory = concat(SAB(History, Input), Input)
        Output = FHR(MotionCompensatedHistory, Input) + Input

        Args:
            x (Tensor): Input tensor of shape (batch, channels, height, width).
            k_cached (Tensor, optional): Cached key tensor from previous frames.
            v_cached (Tensor, optional): Cached value tensor from previous frames.

        Returns:
            Tuple: Output tensor from channel attention, and updated cached key and value tensors.
        """

        # Perform spatial alignment and get the updated cached key-value tensors
        x_spatial, k_tocache, v_tocache = self.spatial_aligner(x, k_cached, v_cached)

        cached_num_frames = x_spatial.shape[1]
        x_spatial =  rearrange(x_spatial, 'b cached_num_frames c h w -> (b cached_num_frames) c h w')
        
        # Compute key and value embeddings of aligned history
        kv = self.kv_dwconv(self.kv(x_spatial))
        k, v = kv.chunk(2, dim=1)   
        
        k = rearrange(k, '(b cached_num_frames) (head c) h w -> b head (cached_num_frames c) (h w)',
                       head=self.num_heads, cached_num_frames=cached_num_frames)
        v = rearrange(v, '(b cached_num_frames) (head c) h w -> b head (cached_num_frames c) (h w)',
                       head=self.num_heads, cached_num_frames=cached_num_frames)

        k = torch.nn.functional.normalize(k, dim=-1)

        #pass the input frame(x) and aligned history(k,v) to the Frame History router
        X_channel, _, _ = self.ChanAttn(x, k, v)

        return X_channel, k_tocache, v_tocache


class CausalHistoryModelTTT(nn.Module):
    """CHM structure with ChannelTTTRouter replacing FHR.

    SAB runs in no-cache mode as a per-frame spatial transformer (windowed
    local + top-k attention + positional encoding), adding spatial mixing
    that ChannelTTTRouter's 1x1/3x3 convs lack. ChannelTTTRouter owns the
    single cache channel — its TTT state persists across frames.

    This avoids the cache-channel conflict: CHM forwards SAB's cache (FHR
    re-derives k/v each frame), but ChannelTTTRouter needs its own persistent
    state. By making SAB stateless here, ChannelTTTRouter独占 the cache channel.

    Args:
        dim: Number of input channels.
        num_heads: Number of attention heads.
        bias: Whether to use bias in conv layers.
        scale_patchsize: SAB window scale (window_size = 2 * scale_patchsize).
        num_frames_tocache: Ignored by ChannelTTTRouter (kept for interface).
    """

    def __init__(self, dim, num_heads, bias, scale_patchsize, num_frames_tocache=1):
        super(CausalHistoryModelTTT, self).__init__()

        # SAB — per-frame spatial transformer (no cross-frame cache)
        self.spatial_aligner = StateAlignBlock(dim, num_heads, bias,
                                               num_frames_tocache,
                                               Scale_patchsize=scale_patchsize)

        # ChannelTTTRouter — owns the cache channel (TTT state)
        self.ChanAttn = ChannelTTTRouter(dim, num_heads, bias, num_frames_tocache)

        self.num_heads = num_heads

    def forward(self, x, k_cached=None, v_cached=None):
        """
        Args:
            x: [B, C, H, W] current frame feature.
            k_cached: [B, head, c, hw] TTT state key from previous frame, or None.
            v_cached: [B, head, c, hw] TTT state value from previous frame, or None.

        Returns:
            (out, K_new, V_new) — output and updated TTT state.
        """
        # SAB as per-frame spatial transformer (no cache → no cross-frame state)
        x_spatial, _, _ = self.spatial_aligner(x, None, None)
        # x_spatial: (b, 1, c, h, w) -> (b, c, h, w)
        x_spatial = x_spatial.squeeze(1)

        # ChannelTTTRouter owns the cache channel (TTT state)
        out, k_tocache, v_tocache = self.ChanAttn(x_spatial, k_cached, v_cached)
        return out, k_tocache, v_tocache

##########################################################################
## Normal Attentions
class ChannelAttention(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super(ChannelAttention, self).__init__()
        self.dim = dim
        self.bias = bias
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(dim, dim*3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim*3, dim*3, kernel_size=3, stride=1, padding=1, groups=dim*3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        


    def forward(self, x, k_cached=None, v_cached=None):
        b,c,h,w = x.shape

        qkv = self.qkv_dwconv(self.qkv(x))
        q,k,v = qkv.chunk(3, dim=1)   
        
        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)


        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = (attn @ v)
        
        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)

        out = self.project_out(out)
        return out, None, None

# ========================================================================== #
# ChannelTTTRouter — FHR 的 TTT 形（定长状态替代 FIFO 缓存）
# ========================================================================== #

def _inv_softplus(x: float) -> float:
    return math.log(math.expm1(x))


def _inv_sigmoid(x: float) -> float:
    return math.log(x / (1.0 - x))


def _ttt_write_ch(
    A: torch.Tensor,        # (b, head, Nq, Ns) attention weights (read from state)
    e: torch.Tensor,        # (b, head, Nq, D)  prediction residual v_hat - v
    k: torch.Tensor,        # (b, head, Nq, D)  current frame key
    K_s: torch.Tensor,      # (b, head, Ns, D)  state key
    V_s: torch.Tensor,      # (b, head, Ns, D)  state value
    lam: torch.Tensor,      # (head, 1, 1)      forget factor
    eta: torch.Tensor,      # (head, 1, 1)      inner learning rate
    huber_scale: float,
    max_norm: float,
    eps: float = 1e-5,
):
    """One-step TTT state update with Huber-gated normalized delta rule.

    g = min(1, delta / |e|) is the Huber gradient clipping ratio — positions
    with large residuals (likely snow in desnow) get downweighted writes.
    All computation in fp32 for AMP stability.
    """
    b = A.shape[0]
    A32, e32, k32 = A.float(), e.float(), k.float()
    K32, V32 = K_s.float(), V_s.float()

    with torch.no_grad():
        delta = e32.abs().reshape(b, -1).median(dim=1).values.view(b, 1, 1, 1)
        delta = (huber_scale * delta).clamp_min(eps)
        g = (delta / e32.abs().clamp_min(eps)).clamp(max=1.0)

    # Normalize by column-sum of A: decouple Ns and attention diffusion from eta
    denom = A32.sum(dim=2).unsqueeze(-1) + eps              # (b, head, Ns, 1)
    dV = torch.einsum("bhnm,bhnd->bhmd", A32, g * e32) / denom
    dK = torch.einsum("bhnm,bhnd->bhmd", A32, k32) / denom

    lam32, eta32 = lam.float().unsqueeze(0), eta.float().unsqueeze(0)
    V_new = lam32 * V32 - eta32 * dV                        # V: delta rule learning
    K_new = lam32 * K32 + (1.0 - lam32) * dK                # K: EMA write

    def _clip(s):
        n = s.norm(dim=-1, keepdim=True)
        return s * (max_norm / n.clamp_min(eps)).clamp(max=1.0)

    return _clip(K_new), _clip(V_new)


class ChannelTTTRouter(nn.Module):
    r"""Replaces FrameHistoryRouter's FIFO cache with a fixed-length TTT state.

    Shares the exact same token layout as FHR (channel tokens, feature dim = h*w),
    so it is a drop-in replacement with these differences:
      - Compute cost ~ FHR with num_frames_tocache=1
      - Cache memory reduced to 1/num_frames_tocache, independent of history length
      - State updated via Huber-gated normalized delta rule instead of FIFO append

    Args:
        dim: Number of input channels.
        num_heads: Number of attention heads.
        bias: Whether to use bias in conv layers.
        num_frames_tocache: Ignored (kept for interface compatibility).
        lam_init: Initial forget factor (0.7 ~ 3.3 frames effective memory).
        eta_init: Initial inner learning rate for delta rule.
        huber_scale: Multiplier for the adaptive Huber threshold.
        state_max_norm: Max L2 norm per state slot (gradient clipping).
    """

    def __init__(self, dim, num_heads, bias=False, num_frames_tocache=1,
                 lam_init=0.9, eta_init=0.1, huber_scale=1.0,
                 state_max_norm=16.0, **kw):
        super().__init__()
        self.dim, self.num_heads = dim, num_heads
        self.head_dim = dim // num_heads
        self.huber_scale, self.state_max_norm = huber_scale, state_max_norm

        self.qkv = nn.Conv2d(dim, dim * 3, 1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, 3, padding=1,
                                    groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, 1, bias=bias)

        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.lam_raw = nn.Parameter(torch.full((num_heads, 1, 1), _inv_sigmoid(lam_init)))
        self.eta_raw = nn.Parameter(torch.full((num_heads, 1, 1), _inv_softplus(eta_init)))

    def forward(self, x, k_cached=None, v_cached=None):
        """
        Args:
            x: [B, C, H, W] current frame feature.
            k_cached: [B, head, c, hw] state key from previous frame, or None.
            v_cached: [B, head, c, hw] state value from previous frame, or None.

        Returns:
            (out, K_new, V_new) — aligned output and updated state.
        """
        b, _, h, w = x.shape
        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)
        q = rearrange(q, "b (head d) h w -> b head d (h w)", head=self.num_heads)
        k = rearrange(k, "b (head d) h w -> b head d (h w)", head=self.num_heads)
        v = rearrange(v, "b (head d) h w -> b head d (h w)", head=self.num_heads)

        # ---- First frame: no history, init state via self-attention ----
        if k_cached is None or v_cached is None:
            qn = F.normalize(q, dim=-1)
            kn = F.normalize(k, dim=-1)
            A = ((qn @ kn.transpose(-2, -1)) * self.temperature).softmax(dim=-1)
            v_hat = A @ v
            out = rearrange(v_hat, "b head d (h w) -> b (head d) h w",
                            head=self.num_heads, h=h, w=w)
            # detach: intentional truncated BPTT — state init is a fixed starting
            # point, gradients do not backprop through it to first-frame features
            return self.project_out(out), k.detach().clone(), v.detach().clone()

        K_s, V_s = k_cached, v_cached
        lam, eta = torch.sigmoid(self.lam_raw), F.softplus(self.eta_raw)

        # ---- Read: soft addressing from state (depends only on <= t-1 state) ----
        qn = F.normalize(q, dim=-1)
        kn = F.normalize(K_s, dim=-1)
        A = ((qn @ kn.transpose(-2, -1)) * self.temperature).softmax(dim=-1)
        v_hat = A @ V_s                                     # (b, head, d, hw)

        # ---- Write: Huber-gated delta rule (must come after read) ----
        K_new, V_new = _ttt_write_ch(A, v_hat - v, k, K_s, V_s, lam, eta,
                                     self.huber_scale, self.state_max_norm)

        out = rearrange(v_hat + v, "b head d (h w) -> b (head d) h w",
                        head=self.num_heads, h=h, w=w)
        return self.project_out(out), K_new.to(x.dtype), V_new.to(x.dtype)


# ========================================================================== #
# SoftAlignTTT — 空间 token 的定长关联记忆 + 相似度隐式对齐
# ========================================================================== #


class _DecoupledRelPosBias(nn.Module):
    """行/列解耦的连续相对位置偏置。完整 (Nq,Ns) 偏置若过 MLP，
    中间激活比注意力矩阵还大；解耦后 MLP 只作用在两张 1D 小表上。
    连续参数化使得训练用 192 patch、测试用整图时可直接外推。"""

    def __init__(self, heads, hidden=32):
        super().__init__()
        self.mlp_r = nn.Sequential(nn.Linear(1, hidden), nn.GELU(),
                                   nn.Linear(hidden, heads, bias=False))
        self.mlp_c = nn.Sequential(nn.Linear(1, hidden), nn.GELU(),
                                   nn.Linear(hidden, heads, bias=False))

    @staticmethod
    def _off(n_q, n_s, device, dtype):
        a = torch.linspace(-1.0, 1.0, n_q, device=device, dtype=dtype)
        b = torch.linspace(-1.0, 1.0, n_s, device=device, dtype=dtype)
        d = a[:, None] - b[None, :]
        return (torch.sign(d) * torch.log1p(8.0 * d.abs())).unsqueeze(-1)

    def forward(self, hq, wq, hs, ws, device, dtype):
        br = self.mlp_r(self._off(hq, hs, device, dtype)).permute(2, 0, 1)
        bc = self.mlp_c(self._off(wq, ws, device, dtype)).permute(2, 0, 1)
        return br, bc


class SoftAlignTTT(nn.Module):
    """空间 token 的定长关联记忆 + 相似度隐式对齐 + 运动补偿帧间预测内圈。

    与模型其余模块的关键差别：这里的 token 是空间位置，
    注意力矩阵为 Nq×Ns —— 仓库里从没有过的空间寻址能力。
    代价随分辨率涨，用 target_grid 统一压到固定网格。

    target_grid: 查询与状态网格统一压到 (target_grid, target_grid)。
                 desnow 默认 24：dec3(48²) 下采样 2、dec2(96²) 下采样 4、
                 dec1(192²) 下采样 8。注意力规模 576 路,梯度比 2304 路强 4×。
    """

    def __init__(self, dim, num_heads, bias=False, num_frames_tocache=1,
                 target_grid=24, lam_init=0.9, eta_init=0.1,
                 huber_scale=1.0, state_max_norm=16.0,
                 use_pos_bias=True, residual_mode='v',
                 topk=None, local_range=None, **kw):
        super().__init__()
        assert dim % num_heads == 0
        self.dim, self.num_heads = dim, num_heads
        self.head_dim = dim // num_heads
        self.target_grid = target_grid
        self.huber_scale, self.state_max_norm = huber_scale, state_max_norm
        self.residual_mode = residual_mode
        self.topk = topk
        self.local_range = local_range

        self.qkv = nn.Conv2d(dim, dim * 3, 1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, 3, padding=1,
                                    groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, 1, bias=bias)

        # 可学对齐投影：让相似度匹配对运动更鲁棒（做法 B 的增强，已内置）
        self.Pq = nn.Parameter(torch.eye(self.head_dim).repeat(num_heads, 1, 1))
        self.Pk = nn.Parameter(torch.eye(self.head_dim).repeat(num_heads, 1, 1))
        # Fix 3: 温度初始值从 log(10) 提到 log(40),帮助逃出均匀吸引子
        self.logit_scale = nn.Parameter(torch.full((num_heads, 1, 1), math.log(40.0)))

        self.pos_bias = _DecoupledRelPosBias(num_heads) if use_pos_bias else None
        # Fix 5: 直接 clamp 参数化,去掉 sigmoid/softplus 的 10× 梯度衰减
        self.lam = nn.Parameter(torch.full((num_heads, 1, 1), lam_init))
        self.eta = nn.Parameter(torch.full((num_heads, 1, 1), eta_init))

    def _grid(self, h, w):
        return min(h, self.target_grid), min(w, self.target_grid)

    def _tok(self, t, gh, gw):
        b = t.shape[0]
        t = F.adaptive_avg_pool2d(t, (gh, gw))
        return t.view(b, self.num_heads, self.head_dim, gh * gw).transpose(-1, -2)

    @staticmethod
    def _local_mask(gh, gw, n, device):
        """patch 网格上曼哈顿距离 ≤ n 的局部注意力掩码，返回 (gh*gw, gh*gw) bool。"""
        y, x = torch.meshgrid(torch.arange(gh, device=device),
                              torch.arange(gw, device=device), indexing='ij')
        yc, xc = y.reshape(-1, 1), x.reshape(-1, 1)
        dist = (yc - yc.T).abs() + (xc - xc.T).abs()
        return dist <= n

    def forward(self, x, k_cached=None, v_cached=None, return_aux=False):
        b, c, h, w = x.shape
        gh, gw = self._grid(h, w)

        qkv = self.qkv_dwconv(self.qkv(x))
        q_m, k_m, v_m = qkv.chunk(3, dim=1)

        if k_cached is None or v_cached is None:
            # 首帧加 self-attention 初始化（仿 ChannelTTTRouter），而非裸 dwconv
            q = self._tok(q_m, gh, gw)
            k = self._tok(k_m, gh, gw)
            v = self._tok(v_m, gh, gw)
            qn = F.normalize(q, dim=-1)
            kn = F.normalize(k, dim=-1)
            A = (qn @ kn.transpose(-2, -1)).softmax(dim=-1)
            v_hat = A @ v
            # Fix 1: out = project_out(v_hat + v),无 dwconv 旁路,梯度全走注意力
            y = (v_hat + v).transpose(-1, -2).reshape(b, self.dim, gh, gw)
            if (gh, gw) != (h, w):
                y = F.interpolate(y, size=(h, w), mode="bilinear", align_corners=False)
            out = self.project_out(y)
            K0, V0 = self._tok(k_m, gh, gw), self._tok(v_m, gh, gw)
            return out, K0.detach().clone(), V0.detach().clone()

        K_s, V_s = k_cached, v_cached
        # Fix 5: 直接 clamp,不用 sigmoid/softplus
        lam = self.lam.clamp(0.5, 0.999)
        eta = self.eta.clamp(0.001, 1.0)
        q = self._tok(q_m, gh, gw)
        k = self._tok(k_m, gh, gw)
        v = self._tok(v_m, gh, gw)

        # ===== 1) 读：隐式对齐与帧间预测在这里坍缩成同一步运算 ===== #
        qp = F.normalize(torch.einsum("bhnd,hde->bhne", q, self.Pq), dim=-1)
        kp = F.normalize(torch.einsum("bhmd,hde->bhme", K_s, self.Pk), dim=-1)
        # Fix 3: clamp 上限提到 log(200)
        scale = self.logit_scale.clamp(max=math.log(200.0)).exp()
        logits = torch.einsum("bhne,bhme->bhnm", qp, kp) * scale

        if self.pos_bias is not None:
            br, bc = self.pos_bias(gh, gw, gh, gw, x.device, logits.dtype)
            logits = logits.view(b, self.num_heads, gh, gw, gh, gw)
            logits = (logits + br[None, :, :, None, :, None]
                             + bc[None, :, None, :, None, :])
            logits = logits.view(b, self.num_heads, gh * gw, gh * gw)

        logits_f = logits.float()
        A_write = logits_f.softmax(dim=-1).to(logits.dtype)   # 写用：稠密，防槽位饿死
        A_read = A_write                                       # 读用：默认稠密
        if self.topk is not None or self.local_range is not None:
            topk_m = local_m = None
            if self.topk is not None:
                _, topk_idx = logits_f.topk(self.topk, dim=-1)
                topk_m = torch.zeros_like(logits_f, dtype=torch.bool).scatter(-1, topk_idx, True)
            if self.local_range is not None:
                local_m = self._local_mask(gh, gw, self.local_range, logits_f.device)
                local_m = local_m.unsqueeze(0).unsqueeze(0)
            # 读稀疏：复刻原版 StateAlignBlock 447-448 行语义
            #   attn = (local_mask*attn + topk_mask*attn) / 2  -> 交集槽位全分、单侧槽位半份
            #   clipped_softmax: 0 分 -> -inf -> softmax -> 重归一化
            if topk_m is not None and local_m is not None:
                scores = (local_m.float() * logits_f + topk_m.float() * logits_f) / 2.0
            elif topk_m is not None:
                scores = topk_m.float() * logits_f
            else:
                scores = local_m.float() * logits_f
            zero = scores == 0
            A_read = scores.masked_fill(zero, float('-inf'))
            A_read = A_read.softmax(dim=-1).masked_fill(zero, 0.0)
            A_read = A_read / (A_read.sum(dim=-1, keepdim=True) + 1e-8)

        # Optional read-only observer hook for addressing diagnostics.
        observer = getattr(self, 'addressing_observer', None)
        if observer is not None:
            observer(self, A_read, h, w, gh, gw)

        v_hat = A_read @ V_s                             # 去雪读出 = 时序可预测分量

        # ===== 2) 写：Huber 门控（顺序红线，必须在读之后；写用稠密 A_write） ===== #
        K_new, V_new = _ttt_write_ch(A_write, v_hat - v, k, K_s, V_s, lam, eta,
                                      self.huber_scale, self.state_max_norm)

        # ===== 3) 出 ===== #
        # Fix 1: out = project_out(v_hat + v),无 dwconv 旁路
        y = (v_hat + v).transpose(-1, -2).reshape(b, self.dim, gh, gw)
        if (gh, gw) != (h, w):
            y = F.interpolate(y, size=(h, w), mode="bilinear", align_corners=False)
        out = self.project_out(y)

        if return_aux:
            ent = -(A_read.clamp_min(1e-9) * A_read.clamp_min(1e-9).log()).sum(-1).mean()
            aux = {"v_hat": y, "residual": v_hat - v, "attn_entropy": ent,
                   "log_Ns": math.log(gh * gw)}
            return out, K_new.to(x.dtype), V_new.to(x.dtype), aux
        return out, K_new.to(x.dtype), V_new.to(x.dtype)


class AlignRouterTTT(nn.Module):
    """SoftAlignTTT(跨帧空间状态) -> ChannelTTTRouter(通道状态) 串行组合。

    信息共享（CHM 式单向）：ChannelTTT 读的是 SoftAlignTTT 对齐后的输出，
    对齐历史流入通道记忆。两个 TTT 状态各自持久、跨帧演化。

    缓存打包：两个状态均为 (b, head, N, head_dim)（ChannelTTT 状态转置后因
    c == dim/num_heads == head_dim），沿 token 维拼接为单张量
    (b, head, Ns+hw, head_dim)，对外接口与单状态模块完全一致，
    模型的 forward / trainer / inference 均无需改动。
    """

    def __init__(self, dim, num_heads, bias=False, num_frames_tocache=1,
                 target_grid=24, topk=None, local_range=None, **kw):
        super().__init__()
        self.head_dim = dim // num_heads
        self.target_grid = target_grid
        self.spatial = SoftAlignTTT(dim, num_heads, bias, num_frames_tocache,
                                    target_grid=target_grid, topk=topk,
                                    local_range=local_range)
        self.channel = ChannelTTTRouter(dim, num_heads, bias, num_frames_tocache)

    def forward(self, x, k_cached=None, v_cached=None):
        b, _, h, w = x.shape
        gh, gw = min(h, self.target_grid), min(w, self.target_grid)
        n_slots = gh * gw
        if k_cached is not None and v_cached is not None:
            K_s, Kc_t = k_cached[:, :, :n_slots], k_cached[:, :, n_slots:]
            V_s, Vc_t = v_cached[:, :, :n_slots], v_cached[:, :, n_slots:]
            K_c, V_c = Kc_t.transpose(-1, -2), Vc_t.transpose(-1, -2)
        else:
            K_s = V_s = K_c = V_c = None

        # ① 跨帧空间对齐 + 空间状态读写（能力保留）
        x_align, K_s_new, V_s_new = self.spatial(x, K_s, V_s)
        # ② 通道 TTT 读对齐输出（共享点）+ 通道状态读写
        out, K_c_new, V_c_new = self.channel(x_align, K_c, V_c)

        # 打包回单张量缓存
        K_new = torch.cat([K_s_new, K_c_new.transpose(-1, -2)], dim=2)
        V_new = torch.cat([V_s_new, V_c_new.transpose(-1, -2)], dim=2)
        return out, K_new, V_new


class TTTAttention(nn.Module):
    r""" Test-Time Training attention block adapted from ViT^3 for video restoration.

    Replaces standard channel attention with TTT inner training:
        1. Simplified SwiGLU inner module (per-head sequence processing)
        2. 3x3 depth-wise convolution inner module (spatial processing)

    Interface matches ChannelAttention: forward(x, k_cached, v_cached) -> (out, None, None)

    Args:
        dim (int): Number of input channels
        num_heads (int): Number of attention heads
        bias (bool): Whether to use bias in conv layers
    """

    def __init__(self, dim, num_heads, bias):
        super(TTTAttention, self).__init__()
        head_dim = dim // num_heads
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = head_dim

        # qkv projection: 3*dim for SwiGLU branch + 3*head_dim for 3x3dwc branch
        qkv_out = dim * 3 + head_dim * 3
        self.qkv = nn.Conv2d(dim, qkv_out, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(qkv_out, qkv_out, kernel_size=3, stride=1,
                                     padding=1, groups=qkv_out, bias=bias)

        # SwiGLU inner module weights
        self.w1 = nn.Parameter(torch.zeros(1, self.num_heads, head_dim, head_dim))
        self.w2 = nn.Parameter(torch.zeros(1, self.num_heads, head_dim, head_dim))

        # 3x3 depth-wise conv inner module weights
        self.w3 = nn.Parameter(torch.zeros(head_dim, 1, 3, 3))

        nn.init.trunc_normal_(self.w1, std=.02)
        nn.init.trunc_normal_(self.w2, std=.02)
        nn.init.trunc_normal_(self.w3, std=.02)

        # Output projection: dim + head_dim -> dim
        self.project_out = nn.Conv2d(dim + head_dim, dim, kernel_size=1, bias=bias)

        # Scale factor (same as ViT^3)
        equivalent_head_dim = 9
        self.scale = equivalent_head_dim ** -0.5

    def inner_train_simplified_swiglu(self, k, v, w1, w2, lr=1.0):
        """
        TTT inner training for the simplified SwiGLU branch.
        Uses hand-derived closed-form gradients (vector-valued loss).

        Args:
            k: [B, num_heads, N, head_dim]
            v: [B, num_heads, N, head_dim]
            w1, w2: [1, num_heads, head_dim, head_dim]
            lr: inner-loop learning rate
        Returns:
            Updated w1, w2
        """
        # --- Backward (hand-derived gradient, same as ViT^3) ---
        e = - v / float(v.shape[2]) * self.scale
        z2 = k @ w2
        sig = torch.sigmoid(z2)
        a = z2 * sig
        g1 = k.transpose(-2, -1) @ (e * a)
        g2 = k.transpose(-2, -1) @ (e * (k @ w1) * (sig * (1.0 + z2 * (1.0 - sig))))

        # --- Clip gradient (for stability) ---
        g1 = g1 / (g1.norm(dim=-2, keepdim=True) + 1.0)
        g2 = g2 / (g2.norm(dim=-2, keepdim=True) + 1.0)

        # --- Step ---
        w1, w2 = w1 - lr * g1, w2 - lr * g2
        return w1, w2

    def inner_train_3x3dwc(self, k, v, w, lr=1.0):
        """
        TTT inner training for the 3x3 depth-wise conv branch.

        Args:
            k: [B, C, H, W]
            v: [B, C, H, W]
            w: [C, 1, 3, 3]
            lr: inner-loop learning rate
        Returns:
            Updated w: [B, C, 1, 3, 3]
        """
        B, C, H, W = k.shape
        e = - v / float(v.shape[2] * v.shape[3]) * self.scale

        # 'prod' implementation (slightly faster, same as ViT^3)
        k_pad = F.pad(k, (1, 1, 1, 1))
        outs = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                ys = 1 + dy
                xs = 1 + dx
                dot = (k_pad[:, :, ys: ys + H, xs: xs + W] * e).sum(dim=(-2, -1))
                outs.append(dot)
        g = torch.stack(outs, dim=-1).reshape(B * C, 1, 3, 3)

        # --- Clip gradient (for stability) ---
        g = g / (g.norm(dim=[-2, -1], keepdim=True) + 1.0)

        # --- Step ---
        w = w.repeat(B, 1, 1, 1) - lr * g
        return w

    def forward(self, x, k_cached=None, v_cached=None):
        """
        Args:
            x: [B, C, H, W]
            k_cached, v_cached: unused (interface compatibility), always None
        Returns:
            (out, None, None)
        """
        b, c, h, w = x.shape
        d = self.head_dim

        # --- qkv projection (1x1 conv + 3x3 dwconv) ---
        qkv = self.qkv_dwconv(self.qkv(x))

        # Split: SwiGLU branch (3*dim) + 3x3dwc branch (3*head_dim)
        q1, k1, v1, q2, k2, v2 = torch.split(
            qkv, [c, c, c, d, d, d], dim=1
        )

        # --- SwiGLU branch: [B, C, H, W] -> [B, num_heads, N, head_dim] ---
        q1 = rearrange(q1, 'b (head c) h w -> b head (h w) c', head=self.num_heads)
        k1 = rearrange(k1, 'b (head c) h w -> b head (h w) c', head=self.num_heads)
        v1 = rearrange(v1, 'b (head c) h w -> b head (h w) c', head=self.num_heads)

        # Inner training + apply
        w1, w2 = self.inner_train_simplified_swiglu(k1, v1, self.w1, self.w2)
        x1 = (q1 @ w1) * F.silu(q1 @ w2)
        x1 = rearrange(x1, 'b head (h w) c -> b (head c) h w', h=h, w=w)

        # --- 3x3dwc branch: [B, head_dim, H, W] ---
        w3 = self.inner_train_3x3dwc(k2, v2, self.w3)
        x2 = F.conv2d(
            q2.reshape(1, b * d, h, w), w3, padding=1, groups=b * d
        )
        x2 = x2.reshape(b, d, h, w)

        # --- Concat and project ---
        out = torch.cat([x1, x2], dim=1)
        out = self.project_out(out)

        return out, None, None


class ReducedAttn(nn.Module):
    def __init__(self, c, DW_Expand=2.0, drop_out_rate=0.):
        super().__init__()
        dw_channel = int(c * DW_Expand)
        self.conv1 = nn.Conv2d(in_channels=c, 
                               out_channels=dw_channel, 
                               kernel_size=1, 
                               padding=0, 
                               stride=1, 
                               groups=1, 
                               bias=True)
        
        self.conv2 = nn.Conv2d(in_channels=dw_channel, 
                               out_channels=dw_channel, 
                               kernel_size=3, 
                               padding=1, 
                               stride=1, 
                               groups=dw_channel,
                               bias=True)
        
        self.conv3 = nn.Conv2d(in_channels=dw_channel, 
                               out_channels=c, 
                               kernel_size=1, 
                               padding=0, 
                               stride=1, 
                               groups=1, 
                               bias=True)
        

        self.dropout1 = nn.Dropout(drop_out_rate) if drop_out_rate > 0. else nn.Identity()
        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)

    def forward(self, inp, k_cached=None, v_cached=None):
        x = self.conv1(inp)
        x = self.conv2(x)
        x = F.gelu(x)
        x = self.conv3(x)
        x = self.dropout1(x)
        return x * self.beta, None, None


##########################################################################
class DesnowAttnBlock(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias, LayerNorm_type, num_heads=1, Scale_patchsize=1, attention_type='channel', FFW_type="GFFW", num_frames_tocache=1, plot_attn=False, topk=None, local_range=None):
        super(DesnowAttnBlock, self).__init__()
        """
        This class gives you the freedom to design custom transfomer blocks with the abilty to 
        specify the attention type and Feed forward fucntion.

        Args:
            dim (int): Dimension of the input feature space.
            ffn_expansion_factor (int): Expansion factor for the Feed Forward Network (FFN).
            bias (bool): Whether to use bias in the layers.
            LayerNorm_type (str): Type of Layer Normalization to use.
            num_blocks (int): Number of DesnowAttnBlocks to be used in the LevelBlock.
            attn_type1 (str): Attention type for the initial blocks. Default is "Channel".
            attn_type2 (str): Attention type for the last block. Default is "CHM".
            FFW_type (str): Type of Feed Forward Network. Default is "GFFW".
            num_frames_tocache (int): Number of frames to cache for the attention mechanism. Default is 1.
            num_heads (int): Number of attention heads in each DesnowAttnBlock. Default is 1.
            Scale_patchsize (int): patch size for the CHM's spatial alignemnt. Default is 1.

        Supported Attention types:
            - `FHR`: Frame History Router for utilizing past information without spatial alignment.
            - `CHM`: Causal History Model for utilizing past information.
            - `Channel`: Channel Attention for feature refinement.
            - `ReducedAttn`: Uses convolutions and gating, replacing Channel Attention to reduce computational complexity.
            - `NoAttn`: Only applies feed-forward layers without any attention mechanism.

        Supported FeedForward Types:
            - `FFW`: Feed Forward.
            - `GFFW`: Gated Feed Forward.

        """
        self.norm1 = LayerNorm(dim, LayerNorm_type)

        if attention_type == "Channel":
            self.attn = ChannelAttention(dim, num_heads, bias)
        elif attention_type == "ReducedAttn":
            self.attn = ReducedAttn(dim)
        elif attention_type == "TTT":
            self.attn = TTTAttention(dim, num_heads, bias)
        elif attention_type == "FHR":  # Caches num_frames_tocache
            self.attn = FrameHistoryRouter(dim, num_heads, bias, num_frames_tocache)
        elif attention_type == "CHM": # Best march14
            self.attn = CausalHistoryModel(dim, num_heads, bias, Scale_patchsize, num_frames_tocache)
        elif attention_type == "ChannelTTT":
            self.attn = ChannelTTTRouter(dim, num_heads, bias, num_frames_tocache)
        elif attention_type == "CHMTTT":  # SAB per-frame + ChannelTTTRouter TTT state
            self.attn = CausalHistoryModelTTT(dim, num_heads, bias, Scale_patchsize, num_frames_tocache)
        elif attention_type == "SoftAlignTTT":
            self.attn = SoftAlignTTT(dim, num_heads, bias, num_frames_tocache,
                                     target_grid=24, topk=topk, local_range=local_range)
        elif attention_type == "AlignRouterTTT":
            self.attn = AlignRouterTTT(dim, num_heads, bias, num_frames_tocache,
                                       target_grid=24, topk=topk, local_range=local_range)
        elif attention_type == "NoAttn":
            self.attn = None
        else:
            print(attention_type, " Not defined")
            exit()
            
        self.norm2 = LayerNorm(dim, LayerNorm_type)

        if FFW_type == "GFFW":
            self.ffn = GatedFeedForward(dim, ffn_expansion_factor, bias)
        elif FFW_type == "FFW":
            self.ffn = FeedForward(dim)
        else:
            print(FFW_type, " Not defined")
            exit()

    def forward(self, x, k_cached=None, v_cached=None):
        if self.attn is None:
            return x + self.ffn(self.norm2(x)), None, None
        else:
            attn_out, k_tocahe, v_tocahe = self.attn(self.norm1(x), k_cached, v_cached)
            x = x + attn_out
            x = x + self.ffn(self.norm2(x))
            return x, k_tocahe, v_tocahe

class LevelBlock(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias, LayerNorm_type, num_blocks,
                  attn_type1="Channel", attn_type2="CHM", FFW_type="GFFW", num_frames_tocache=1, num_heads=1, Scale_patchsize=1, topk=None, local_range=None):
        super(LevelBlock, self).__init__()
        """
        Initializes multiple `DesnowAttnBlock` layers where the last blocks use `CHM` or 'FHR' 
        attention to handle historical dependencies, while the initial layers use a different
        attention type like `Channel` or `ReducedAttn`.

        Args:
            dim (int): Dimension of the input feature space.
            ffn_expansion_factor (int): Expansion factor for the Feed Forward Network (FFN).
            bias (bool): Whether to use bias in the layers.
            LayerNorm_type (str): Type of Layer Normalization to use.
            num_blocks (int): Number of DesnowAttnBlocks to be used in the LevelBlock.
            attn_type1 (str): Attention type for the initial blocks. Default is "Channel".
            attn_type2 (str): Attention type for the last block. Default is "CHM".
            FFW_type (str): Type of Feed Forward Network. Default is "GFFW".
            num_frames_tocache (int): Number of frames to cache for the attention mechanism. Default is 1.
            num_heads (int): Number of attention heads in each DesnowAttnBlock. Default is 1.
            Scale_patchsize (int): patch size for the CHM's spatial alignemnt. Default is 1.

        Attention type options used:
        - `FHR`: Frame History Router for utilizing past information without spatial alignment.
        - `CHM`: Causal History Model for utilizing past information.
        - `Channel`: Channel Attention for feature refinement.
        - `ReducedAttn`: Uses convolutions and gating, replacing Channel Attention to reduce computational complexity.
        - `NoAttn`: Only applies feed-forward layers without any attention mechanism.
        """
        self.num_blocks = num_blocks
        Block_list = []
            
        for _ in range(num_blocks - 1):
            Block_list.append(DesnowAttnBlock(dim=dim, num_heads=num_heads, 
                             ffn_expansion_factor=ffn_expansion_factor, bias=bias, 
                             LayerNorm_type=LayerNorm_type, attention_type=attn_type1, FFW_type=FFW_type, num_frames_tocache=num_frames_tocache, Scale_patchsize=Scale_patchsize, topk=topk, local_range=local_range))
            
        Block_list.append(DesnowAttnBlock(dim=dim, num_heads=num_heads, 
                        ffn_expansion_factor=ffn_expansion_factor, bias=bias, 
                        LayerNorm_type=LayerNorm_type, attention_type=attn_type2, FFW_type=FFW_type, num_frames_tocache=num_frames_tocache, Scale_patchsize=Scale_patchsize, topk=topk, local_range=local_range) )
            
        self.transformer_blocks = nn.ModuleList(Block_list)

    def forward(self, x, k_cached=None, v_cached=None):
        for i in range(self.num_blocks - 1):
            x, _, _ = self.transformer_blocks[i](x)

        # Pass k_cached and v_cached to the last block
        out1, k_tocahe, v_tocahe = self.transformer_blocks[-1](x, k_cached, v_cached)
        if k_tocahe != None:
            return out1, k_tocahe, v_tocahe
        else:
            return out1, None, None
      
class LatentCacheBlock(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias, LayerNorm_type, num_blocks,
                  attn_type1="FHR", attn_type2="Channel", attn_type3="FHR", FFW_type="GFFW", num_frames_tocache=1, num_heads=1, topk=None, local_range=None):
        super(LatentCacheBlock, self).__init__()
        """
        Initializes multiple `DesnowAttnBlock` layers where the first and last blocks use `CHM` or 'FHR' 
        attention to handle historical dependencies, while the intermediate layers use a different
        attention type like `Channel` or `ReducedAttn`.

        Args:
            dim (int): Dimension of the input feature space.
            ffn_expansion_factor (int): Expansion factor for the Feed Forward Network (FFN).
            bias (bool): Whether to use bias in the layers.
            LayerNorm_type (str): Type of Layer Normalization to use.
            num_blocks (int): Number of DesnowAttnBlocks to be used in the LevelBlock.
            attn_type1 (str): Attention type for the latent middle blocks. Default is "Channel".
            attn_type2 (str): Attention type for the first block. Default is "CHM".
            attn_type2 (str): Attention type for the last block. Default is "CHM".
            FFW_type (str): Type of Feed Forward Network. Default is "GFFW".
            num_frames_tocache (int): Number of frames to cache for the attention mechanism. Default is 1.
            num_heads (int): Number of attention heads in each DesnowAttnBlock. Default is 1.
            Scale_patchsize (int): patch size for the CHM's spatial alignemnt. Default is 1.

        Attention type options used:
        - `FHR`: Frame History Router for utilizing past information without spatial alignment.
        - `CHM`: Causal History Model for utilizing past information.
        - `Channel`: Channel Attention for feature refinement.
        - `ReducedAttn`: Uses convolutions and gating, replacing Channel Attention to reduce computational complexity.
        - `NoAttn`: Only applies feed-forward layers without any attention mechanism.
        """
        self.num_blocks = num_blocks
        Block_list = []
        if self.num_blocks < 2:
            print("LatentCacheBlock should have more than 2 layers")
            exit()

        Block_list.append(DesnowAttnBlock(dim=dim, num_heads=num_heads, 
                        ffn_expansion_factor=ffn_expansion_factor, bias=bias, 
                        LayerNorm_type=LayerNorm_type, attention_type=attn_type1, FFW_type=FFW_type, num_frames_tocache= num_frames_tocache, plot_attn=True, topk=topk, local_range=local_range) )
        
        if self.num_blocks > 2:
            for _ in range(self.num_blocks - 2):
                Block_list.append(DesnowAttnBlock(dim=dim, num_heads=num_heads, 
                                ffn_expansion_factor=ffn_expansion_factor, bias=bias, 
                                LayerNorm_type=LayerNorm_type, attention_type=attn_type2, FFW_type=FFW_type, num_frames_tocache= num_frames_tocache, topk=topk, local_range=local_range) )
            
        Block_list.append(DesnowAttnBlock(dim=dim, num_heads=num_heads, 
                        ffn_expansion_factor=ffn_expansion_factor, bias=bias, 
                        LayerNorm_type=LayerNorm_type, attention_type=attn_type3, FFW_type=FFW_type, num_frames_tocache= num_frames_tocache, plot_attn=True, topk=topk, local_range=local_range) )
            
        self.transformer_blocks = nn.ModuleList(Block_list)

    def forward(self, x, k1_cached=None, v1_cached=None, k2_cached=None, v2_cached=None):
        out, k1_tocahe, v1_tocahe = self.transformer_blocks[0](x, k1_cached, v1_cached)

        if self.num_blocks > 2:
            for i in range(1, self.num_blocks - 1):
                out, _, _ = self.transformer_blocks[i](out)

        out, k2_tocahe, v2_tocahe = self.transformer_blocks[-1](out, k2_cached, v2_cached)

        return out, k1_tocahe, v1_tocahe, k2_tocahe, v2_tocahe


##########################################################################
class CausalDesnowNet(nn.Module):
    def __init__(self,
        inp_channels,
        out_channels,
        dim,
        Enc_blocks,
        Middle_blocks,
        Dec_blocks,
        num_heads, 
        num_refinement_blocks,
        ffn_expansion_factor,
        bias,
        LayerNorm_type,
        num_heads_blks,

        # Encoder attention types
        encoder1_attn_type1, encoder1_attn_type2,
        encoder2_attn_type1, encoder2_attn_type2,
        encoder3_attn_type1, encoder3_attn_type2,

        # Decoder attention types
        decoder1_attn_type1, decoder1_attn_type2,
        decoder2_attn_type1, decoder2_attn_type2,
        decoder3_attn_type1, decoder3_attn_type2,

        # FFW types for each encoder and decoder level
        encoder1_ffw_type, encoder2_ffw_type, encoder3_ffw_type,
        decoder1_ffw_type, decoder2_ffw_type, decoder3_ffw_type,

        # Latent
        latent_attn_type1, latent_attn_type2, latent_attn_type3, latent_ffw_type,

        # Refinement
        refinement_attn_type1, refinement_attn_type2, refinement_ffw_type,


        use_both_input,
        num_frames_tocache,
        topk=None,
        local_range=None):
        super(CausalDesnowNet, self).__init__()
        if use_both_input:
            inp_channels *= 2
        self.use_both_input = use_both_input
        self.num_heads = num_heads
        self.input_projection = nn.Conv2d(inp_channels, 
                                     dim, kernel_size=3, 
                                     stride=1, padding=1, 
                                     bias=bias) 
        
        # Encoder Levels
        self.encoder_level1 = LevelBlock(dim=dim, bias=bias, ffn_expansion_factor=ffn_expansion_factor,
                                          LayerNorm_type=LayerNorm_type, num_blocks=Enc_blocks[0],
                                          attn_type1=encoder1_attn_type1, attn_type2=encoder1_attn_type2,
                                          FFW_type=encoder1_ffw_type, num_frames_tocache=num_frames_tocache, num_heads=self.num_heads[0], topk=topk, local_range=local_range)
        
        self.down1_2 = Downsample(dim)  # From Level 1 to Level 2
        self.encoder_level2 = LevelBlock(dim=int(dim*2**1), bias=bias, ffn_expansion_factor=ffn_expansion_factor,
                                          LayerNorm_type=LayerNorm_type, num_blocks=Enc_blocks[1],
                                          attn_type1=encoder2_attn_type1, attn_type2=encoder2_attn_type2,
                                          FFW_type=encoder2_ffw_type, num_frames_tocache=num_frames_tocache, num_heads=self.num_heads[1], topk=topk, local_range=local_range)
        
        self.down2_3 = Downsample(int(dim*2**1))  # From Level 2 to Level 3
        self.encoder_level3 = LevelBlock(dim=int(dim*2**2), bias=bias, ffn_expansion_factor=ffn_expansion_factor,
                                          LayerNorm_type=LayerNorm_type, num_blocks=Enc_blocks[2],
                                          attn_type1=encoder3_attn_type1, attn_type2=encoder3_attn_type2, 
                                          FFW_type=encoder3_ffw_type, num_frames_tocache=num_frames_tocache, num_heads=self.num_heads[2], topk=topk, local_range=local_range)

        # Middle block
        self.down3_4 = Downsample(int(dim*2**2)) ## From Level 3 to Level 4
        self.latent = LatentCacheBlock(dim=int(dim*2**3), ffn_expansion_factor=ffn_expansion_factor,
                                       bias=bias, LayerNorm_type=LayerNorm_type, num_blocks=Middle_blocks,
                                       attn_type1=latent_attn_type1, attn_type2=latent_attn_type2, 
                                       attn_type3=latent_attn_type3, FFW_type=latent_ffw_type, 
                                       num_frames_tocache=num_frames_tocache, num_heads=self.num_heads[3], topk=topk, local_range=local_range)

        # Decoder Levels
        self.up4_3 = Upsample(int(dim*2**3))  # From Level 4 to Level 3
        self.reduce_chan_level3 = nn.Conv2d(int(dim*2**3), int(dim*2**2), kernel_size=1, bias=bias)
        self.decoder_level3 = LevelBlock(dim=int(dim*2**2), ffn_expansion_factor=ffn_expansion_factor,
                                         bias=bias, LayerNorm_type=LayerNorm_type, num_blocks=Dec_blocks[0],
                                         attn_type1=decoder1_attn_type1, attn_type2=decoder1_attn_type2, 
                                         FFW_type=decoder1_ffw_type, num_frames_tocache=num_frames_tocache, num_heads=self.num_heads[2], Scale_patchsize=2, topk=topk, local_range=local_range)
        
        self.up3_2 = Upsample(int(dim*2**2)) ## From Level 3 to Level 2
        self.reduce_chan_level2 = nn.Conv2d(int(dim*2**2), int(dim*2**1), kernel_size=1, bias=bias)
        self.decoder_level2 = LevelBlock(dim=int(dim*2**1), ffn_expansion_factor=ffn_expansion_factor,
                                           bias=bias, LayerNorm_type=LayerNorm_type, num_blocks=Dec_blocks[1],
                                           attn_type1=decoder2_attn_type1, attn_type2=decoder2_attn_type2, 
                                           FFW_type=decoder2_ffw_type, num_frames_tocache=num_frames_tocache, num_heads=self.num_heads[1], Scale_patchsize=4, topk=topk, local_range=local_range)
        
        
        self.up2_1 = Upsample(int(dim*2**1))  ## From Level 2 to Level 1 
        self.reduce_chan_level1 = nn.Conv2d(int(dim*2**1), int(dim*1), kernel_size=1, bias=bias)
        self.decoder_level1 = LevelBlock(dim=int(dim*1), ffn_expansion_factor=ffn_expansion_factor,
                                           bias=bias, LayerNorm_type=LayerNorm_type, num_blocks=Dec_blocks[2],
                                           attn_type1=decoder3_attn_type1, attn_type2=decoder3_attn_type2, 
                                           FFW_type=decoder3_ffw_type, num_frames_tocache=2, num_heads=self.num_heads[0], Scale_patchsize=8, topk=topk, local_range=local_range)
        
        # Refinement Block
        self.refinement = LevelBlock(dim=int(dim*1), ffn_expansion_factor=ffn_expansion_factor,
                                     bias=bias, LayerNorm_type=LayerNorm_type, num_blocks=num_refinement_blocks,
                                     attn_type1=refinement_attn_type1, attn_type2=refinement_attn_type2, 
                                     FFW_type=refinement_ffw_type, num_frames_tocache=num_frames_tocache, num_heads=self.num_heads[0], topk=topk, local_range=local_range)
        
        self.ending = nn.Conv2d(in_channels=int(dim*1),
                                 out_channels=out_channels,
                                 kernel_size=3,
                                 padding=1,
                                 stride=1,
                                 groups=1,
                                 bias=True)
        
        self.padder_size = (2**3)*4

    def forward(self, inp_img_, k_cached=None, v_cached=None):
        B, _, C, H, W = inp_img_.shape
        inp_img_ = self.check_image_size(inp_img_)
        if k_cached == None:
            k_cached = [None] * 8
            v_cached = [None] * 8

        #initializaing KV cache to save the history of the frames
        k_to_cache = []
        v_to_cache = []

        if self.use_both_input:
            previous, current = inp_img_[:, 0, :, :, :], inp_img_[:, 1, :, :, :]
            inp_img = torch.cat([previous, 
                                current], dim=1)
        else:
            inp_img = inp_img_[:, 1, :, :, :]
            current = inp_img
        
        inp_enc_level1 = self.input_projection(inp_img.float())
        
        out_enc_level1, k1_tocahe, v1_tocahe = self.encoder_level1(inp_enc_level1, 
                                                                   k_cached[0], 
                                                                   v_cached[0])
        k_to_cache.append(k1_tocahe)
        v_to_cache.append(v1_tocahe)

        inp_enc_level2 = self.down1_2(out_enc_level1)
        out_enc_level2, k2_tocahe, v2_tocahe = self.encoder_level2(inp_enc_level2, 
                                                                   k_cached[1], 
                                                                   v_cached[1])
        k_to_cache.append(k2_tocahe)
        v_to_cache.append(v2_tocahe)

        inp_enc_level3 = self.down2_3(out_enc_level2)
        out_enc_level3, k3_tocahe, v3_tocahe = self.encoder_level3(inp_enc_level3, 
                                                                   k_cached[2], 
                                                                   v_cached[2]) 
        k_to_cache.append(k3_tocahe)
        v_to_cache.append(v3_tocahe)

        inp_enc_level4 = self.down3_4(out_enc_level3)        

        latent, k4_tocahe, v4_tocahe, k5_tocahe, v5_tocahe = self.latent(inp_enc_level4, 
                                                                         k_cached[3], v_cached[3],
                                                                         k_cached[4], v_cached[4]) 
        k_to_cache.append(k4_tocahe)
        k_to_cache.append(k5_tocahe)

        v_to_cache.append(v4_tocahe)
        v_to_cache.append(v5_tocahe)


        inp_dec_level3 = self.up4_3(latent)
        inp_dec_level3 = torch.cat([inp_dec_level3, out_enc_level3], 1)
        inp_dec_level3 = self.reduce_chan_level3(inp_dec_level3)
        out_dec_level3, k6_tocahe, v6_tocahe = self.decoder_level3(inp_dec_level3, 
                                                                   k_cached[5], 
                                                                   v_cached[5]) 

        k_to_cache.append(k6_tocahe)
        v_to_cache.append(v6_tocahe)

        inp_dec_level2 = self.up3_2(out_dec_level3)
        inp_dec_level2 = torch.cat([inp_dec_level2, out_enc_level2], 1)
        inp_dec_level2 = self.reduce_chan_level2(inp_dec_level2)
        out_dec_level2, k7_tocahe, v7_tocahe = self.decoder_level2(inp_dec_level2, 
                                                                   k_cached[6], 
                                                                   v_cached[6]) 
        k_to_cache.append(k7_tocahe)
        v_to_cache.append(v7_tocahe)

        inp_dec_level1 = self.up2_1(out_dec_level2)
        inp_dec_level1 = torch.cat([inp_dec_level1, out_enc_level1], 1)
        inp_dec_level1 = self.reduce_chan_level1(inp_dec_level1)
        out_dec_level1, k8_tocahe, v8_tocahe = self.decoder_level1(inp_dec_level1, 
                                                                   k_cached[7], 
                                                                   v_cached[7])

        k_to_cache.append(k8_tocahe)
        v_to_cache.append(v8_tocahe)

        out_dec_level1, _, _ = self.refinement(out_dec_level1)

        ending = self.ending(out_dec_level1) + current

        return (ending[:, :, :H, :W],
                k_to_cache,
                v_to_cache)

    def check_image_size(self, x):
        _, _, _, h, w = x.size()
        mod_pad_h = (self.padder_size - h % self.padder_size) % self.padder_size
        mod_pad_w = (self.padder_size - w % self.padder_size) % self.padder_size
        x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h))
        return x

import time
def measure_inference_speed(model, data, max_iter=200, log_interval=50):
    model.eval()

    # the first several iterations may be very slow so skip them
    num_warmup = 5
    pure_inf_time = 0
    fps = 0

    # benchmark with 2000 image and take the average
    for i in range(max_iter):

        torch.cuda.synchronize()
        start_time = time.perf_counter()

        with torch.no_grad():
            model(*data)

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start_time

        if i >= num_warmup:
            pure_inf_time += elapsed
            if (i + 1) % log_interval == 0:
                fps = (i + 1 - num_warmup) / pure_inf_time
                print(
                    f'Done image [{i + 1:<3}/ {max_iter}], '
                    f'fps: {fps:.1f} img / s, '
                    f'times per image: {1000 / fps:.1f} ms / img',
                    flush=True)

        if (i + 1) == max_iter:
            fps = (i + 1 - num_warmup) / pure_inf_time
            print(
                f'Overall fps: {fps:.1f} img / s, '
                f'times per image: {1000 / fps:.1f} ms / img',
                flush=True)
            break
    return fps

# ========================================================================== #
# SoftAlignTTT 自检
# ========================================================================== #


@torch.no_grad()
def _softalign_shapes():
    """按 desnow 配置（patch 192, dim 64, heads [1,2,4,8]）核对三个解码 level。"""
    cfgs = [("decoder_level3", 256, 4, 48),
            ("decoder_level2", 128, 2, 96),
            ("decoder_level1", 64, 1, 192)]
    for name, dim, heads, res in cfgs:
        m = SoftAlignTTT(dim, heads, target_grid=24)
        x = torch.randn(1, dim, res, res)
        out, K, V = m(x)
        out, K, V = m(x, K, V)
        assert out.shape == x.shape, f"{name}: out {out.shape} != {x.shape}"
        print(f"{name:16s} dim={dim:4d} heads={heads} res={res:3d} "
              f"-> state {tuple(K.shape)}")


def _softalign_causality_check():
    m = SoftAlignTTT(64, 2, target_grid=16)
    x = torch.randn(1, 64, 32, 32)
    _, K, V = m(x)
    out, K2, V2, aux = m(x, K, V, return_aux=True)
    g = torch.autograd.grad(aux["v_hat"].sum(), [K2, V2],
                            allow_unused=True, retain_graph=True)
    assert all(t is None for t in g), "因果红线被破坏：读出依赖了更新后的状态"
    assert not torch.equal(K2, K), "状态没被更新，写入路径失效"
    print("[ok] SoftAlignTTT 因果检查通过：先读后写")


if __name__ == '__main__':
    import sys
    # 如果命令行有 --self-test 标志，只运行自检
    if "--self-test" in sys.argv:
        _softalign_shapes()
        _softalign_causality_check()
        sys.exit(0)

    from ptflops import get_model_complexity_info
    from basicsr.utils.options import parse

    opt = parse(
                "options/inference.yml",
                 is_train=True)

    model = create_video_model(opt)

    inp_shape = (2, 3, 256, 256)
    macs, params = get_model_complexity_info(model, inp_shape, 
                                             verbose=False, 
                                             print_per_layer_stat=False)
    print(f"MACs: {macs}")
    print(f"Params: {params}")

    # device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    data = torch.randn((1, *inp_shape))
    print(device)
    measure_inference_speed(model.to(device), (data.to(device),), max_iter=500, log_interval=50)
