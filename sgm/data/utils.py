import numpy as np
from astropy.io import fits
from astropy.nddata import Cutout2D
from astropy.wcs import WCS
from astropy.io.fits import Header
from reproject import reproject_interp


def ensure_native_byteorder(image: np.ndarray) -> np.ndarray:
    if image.dtype.byteorder not in ('=', '|'):
        image = image.byteswap().view(image.dtype.newbyteorder())
    return image


def normalize_image(image):
    max_v = np.max(image, axis=(1,2), keepdims=True)
    min_v = np.min(image, axis=(1,2), keepdims=True)
    return (image - min_v) / (max_v - min_v)


def standardize_image(image, mean, std):
    return (image - mean) / std


def del_target_channel(image, target_channel: list):
    """删除指定通道"""
    all_channels = list(range(image.shape[0]))
    keep_channels = [i for i in all_channels if i not in target_channel]
    return image[keep_channels]


def center_crop(image, position, target_size):
    """中心裁剪（使用Cutout2D）"""
    if image.ndim == 2:
        cutout = Cutout2D(image, position, target_size, mode='partial', fill_value=0)
        return cutout.data
    
    cutout_data = []
    for i in range(image.shape[0]):
        cutout = Cutout2D(image[i], position, target_size, mode='partial', fill_value=0)
        cutout_data.append(cutout.data)
    return np.array(cutout_data)


def rotate_image_with_wcs(image, angle, pixel_scale=1.0):
    """
    使用WCS和reproject旋转图像
    
    Args:
        image: 输入图像 (C, H, W) 或 (H, W)
        angle: 旋转角度（度数，任意角度）
        pixel_scale: 像素尺度（角秒/像素）
    
    Returns:
        旋转后的图像
    """
    if angle == 0:
        return image
    
    from reproject import reproject_interp
    
    is_2d = image.ndim == 2
    if is_2d:
        image = image[np.newaxis, ...]
    
    c, h, w = image.shape
    center_x = w / 2
    center_y = h / 2
    
    # 创建输入WCS（未旋转）
    input_header = Header()
    input_header['NAXIS'] = 2
    input_header['NAXIS1'] = w
    input_header['NAXIS2'] = h
    input_header['CRPIX1'] = center_x
    input_header['CRPIX2'] = center_y
    input_header['CRVAL1'] = 0.0
    input_header['CRVAL2'] = 0.0
    input_header['CTYPE1'] = 'RA---TAN'
    input_header['CTYPE2'] = 'DEC--TAN'
    cd_scale = pixel_scale / 3600.0
    input_header['CD1_1'] = -cd_scale
    input_header['CD1_2'] = 0.0
    input_header['CD2_1'] = 0.0
    input_header['CD2_2'] = cd_scale
    input_wcs = WCS(input_header)
    
    # 创建输出WCS（旋转后）
    output_header = Header()
    output_header['NAXIS'] = 2
    output_header['NAXIS1'] = w
    output_header['NAXIS2'] = h
    output_header['CRPIX1'] = center_x
    output_header['CRPIX2'] = center_y
    output_header['CRVAL1'] = 0.0
    output_header['CRVAL2'] = 0.0
    output_header['CTYPE1'] = 'RA---TAN'
    output_header['CTYPE2'] = 'DEC--TAN'
    
    # 应用旋转矩阵
    angle_rad = np.deg2rad(angle)
    cos_a = np.cos(angle_rad)
    sin_a = np.sin(angle_rad)
    output_header['CD1_1'] = -cd_scale * cos_a
    output_header['CD1_2'] = cd_scale * sin_a
    output_header['CD2_1'] = cd_scale * sin_a
    output_header['CD2_2'] = cd_scale * cos_a
    output_wcs = WCS(output_header)
    
    # 对每个通道进行重投影（旋转）
    rotated = []
    for i in range(c):
        array, _ = reproject_interp((image[i], input_wcs), output_wcs, 
                                    shape_out=(h, w), order='bicubic')
        # 将NaN值替换为0
        array = np.nan_to_num(array, nan=0.0, copy=False)
        rotated.append(array)
    
    result = np.array(rotated)
    return result[0] if is_2d else result


def get_crop_position(image, target_h, target_w, random_crop=False, current_pos=None):
    """
    获取裁剪位置
    
    Args:
        image: 输入图像
        target_h: 目标高度
        target_w: 目标宽度
        random_crop: 是否随机裁剪（使用高斯分布）
        current_pos: 已有位置（如果提供则直接返回）
    """
    if current_pos is not None:
        return current_pos
    
    img_h, img_w = image.shape[-2], image.shape[-1]
    
    if not random_crop:
        return (img_h // 2, img_w // 2)
    
    min_h, max_h = target_h // 2, img_h - target_h // 2
    min_w, max_w = target_w // 2, img_w - target_w // 2
    
    if min_h >= max_h or min_w >= max_w:
        return (img_h // 2, img_w // 2)
    
    center_h, center_w = img_h // 2, img_w // 2
    sigma_h, sigma_w = target_h * 3 // 8, target_w * 3 // 8
    
    h_offset = np.random.normal(0, sigma_h)
    w_offset = np.random.normal(0, sigma_w)
    
    h_pos = int(np.clip(center_h + h_offset, min_h, max_h))
    w_pos = int(np.clip(center_w + w_offset, min_w, max_w))
    
    return (h_pos, w_pos)


def invvar_to_sigma(invvar_data, eps=1e-5, clip_min=1e-5, clip_max=1.0):
    """
    invvar转sigma: sigma = 1/sqrt(invvar)，并裁剪到合理范围
    
    安全处理：
    1. 将负数和零invvar设置为eps（对应最大sigma）
    2. 计算sigma = 1/sqrt(invvar)
    3. 裁剪到[clip_min, clip_max]范围
    
    Args:
        invvar_data: invvar数据（方差的倒数）
        eps: 防止除零的小量（默认1e-5）
        clip_min: sigma最小值（默认1e-5）
        clip_max: sigma最大值（默认1.0）
    
    Returns:
        sigma数据（裁剪到[clip_min, clip_max]范围）
    """
    # 创建副本避免修改原始数据
    invvar_safe = np.array(invvar_data, dtype=np.float64)
    
    # 将非正数和无效值设置为eps
    invvar_safe[invvar_safe <= 0] = eps
    invvar_safe[~np.isfinite(invvar_safe)] = eps
    
    # 计算sigma（使用with语句抑制警告）
    with np.errstate(invalid='ignore', divide='ignore'):
        sigma = 1.0 / np.sqrt(invvar_safe)
    
    # 处理可能的NaN和Inf
    sigma = np.nan_to_num(sigma, nan=clip_max, posinf=clip_max, neginf=clip_max)
    
    # 裁剪到合理范围
    sigma = np.clip(sigma, clip_min, clip_max)
    
    return sigma.astype(np.float32)


def rms_to_sigma(rms_data, clip_min=1e-5, clip_max=1.0):
    """
    将RMS转换为sigma（实际上就是直接裁剪，但需要处理异常值）
    
    安全处理：
    1. 将NaN和Inf替换为clip_max
    2. 将负数替换为clip_max
    3. 裁剪到[clip_min, clip_max]范围
    
    Args:
        rms_data: RMS数据（标准差）
        clip_min: sigma最小值（默认1e-5）
        clip_max: sigma最大值（默认1.0）
    
    Returns:
        sigma数据（裁剪到[clip_min, clip_max]范围）
    """
    # 创建副本
    sigma = np.array(rms_data, dtype=np.float32)
    
    # 处理NaN和Inf
    sigma = np.nan_to_num(sigma, nan=clip_max, posinf=clip_max, neginf=clip_max)
    
    # 处理负数
    sigma[sigma < 0] = clip_max
    
    # 裁剪到合理范围
    sigma = np.clip(sigma, clip_min, clip_max)
    
    return sigma


def convert_flux_zeropoint(flux_data, from_zp=30, to_zp=22.5):
    factor = 10 ** (0.4 * (to_zp - from_zp))
    return flux_data * factor


def convert_invvar_zeropoint(invvar_data, from_zp=30, to_zp=22.5):
    factor = 10 ** (0.4 * (to_zp - from_zp))
    return invvar_data / (factor ** 2)


def reproj(img_data, img_header, apply_zp_conv=False, from_zp=30, to_zp=22.5, is_invvar=False, 
           from_pixel_scale=0.262, to_pixel_scale=0.1):
    """
    图像重投影/重采样（分辨率转换，例如 0.262" -> 0.1"）
    
    功能：纯粹的分辨率重采样，不依赖FITS文件中的WCS信息
    通过创建合成WCS来使用reproject包进行高质量重采样
    
    Args:
        img_data: 输入图像数据 (C, H, W)
        img_header: FITS头信息（可选，如果有真实WCS会优先使用）
        apply_zp_conv: 是否应用零点转换
        from_zp: 源零点
        to_zp: 目标零点
        is_invvar: 是否为invvar数据
        from_pixel_scale: 源像素尺度（角秒/像素），默认0.262
        to_pixel_scale: 目标像素尺度（角秒/像素），默认0.1
    """
    # 输入数据形状
    c, h_in, w_in = img_data.shape
    
    # 计算输出尺寸（基于像素尺度比例）
    scale_factor = from_pixel_scale / to_pixel_scale
    h_out = int(h_in * scale_factor)
    w_out = int(w_in * scale_factor)
    
    # 创建输入WCS（合成的，与实际天文坐标无关）
    input_header = Header()
    input_header['NAXIS'] = 2
    input_header['NAXIS1'] = w_in
    input_header['NAXIS2'] = h_in
    input_header['CRPIX1'] = (w_in + 1) / 2.0  # 图像中心
    input_header['CRPIX2'] = (h_in + 1) / 2.0
    input_header['CRVAL1'] = 0.0  # 任意参考点
    input_header['CRVAL2'] = 0.0
    input_header['CTYPE1'] = 'RA---TAN'
    input_header['CTYPE2'] = 'DEC--TAN'
    input_header['CDELT1'] = -from_pixel_scale / 3600.0  # 转换为度
    input_header['CDELT2'] = from_pixel_scale / 3600.0
    
    # 尝试从原始header获取天文坐标信息（如果有的话）
    if img_header is not None:
        try:
            wcs_original = WCS(img_header)
            if wcs_original.has_celestial:
                wcs_2d = wcs_original.celestial
                # 使用真实的WCS信息
                for key in ['CRVAL1', 'CRVAL2']:
                    if key in img_header:
                        input_header[key] = img_header[key]
        except:
            pass  # 如果WCS解析失败，使用合成的WCS
    
    wcs_in = WCS(input_header)
    
    # 创建输出WCS（更高分辨率）
    output_header = Header()
    output_header['NAXIS'] = 2
    output_header['NAXIS1'] = w_out
    output_header['NAXIS2'] = h_out
    output_header['CRPIX1'] = (w_out + 1) / 2.0
    output_header['CRPIX2'] = (h_out + 1) / 2.0
    output_header['CRVAL1'] = input_header['CRVAL1']
    output_header['CRVAL2'] = input_header['CRVAL2']
    output_header['CTYPE1'] = 'RA---TAN'
    output_header['CTYPE2'] = 'DEC--TAN'
    output_header['CDELT1'] = -to_pixel_scale / 3600.0
    output_header['CDELT2'] = to_pixel_scale / 3600.0
    
    wcs_out = WCS(output_header)
    shape_out = (h_out, w_out)
    
    # 对每个通道进行重投影
    resampled = []
    for i in range(c):
        array, _ = reproject_interp(
            (img_data[i], wcs_in), 
            wcs_out, 
            shape_out=shape_out,
            order='bicubic'
        )
        
        # 处理NaN值（用0填充，或者用最近邻插值）
        if np.isnan(array).any():
            # 对于边缘的NaN值，用0填充
            array = np.nan_to_num(array, nan=0.0)
        
        # 应用零点转换（如果需要）
        if apply_zp_conv:
            array = convert_invvar_zeropoint(array, from_zp, to_zp) if is_invvar else convert_flux_zeropoint(array, from_zp, to_zp)
        
        resampled.append(array)
    
    return np.stack(resampled, axis=0)


def euclid_fits_reader(file_path):
    """Euclid FITS读取器"""
    if fits.getheader(file_path, 5).get("BAND") != "VIS":
        data = fits.getdata(file_path, 6)
    else:
        data = fits.getdata(file_path, 5)
    if data.ndim == 2:
        data = data.reshape(1, data.shape[0], data.shape[1])
    return ensure_native_byteorder(data)
