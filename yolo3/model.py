"""YOLO_v3 Model Defined in Keras."""

from functools import wraps

import numpy as np
import tensorflow as tf
from keras import backend as K
from keras.layers import Conv2D, Add, ZeroPadding2D, UpSampling2D, Concatenate, MaxPooling2D
from keras.layers.advanced_activations import LeakyReLU
from keras.layers.normalization import BatchNormalization
from keras.models import Model
from keras.regularizers import l2

from yolo3.utils import compose


@wraps(Conv2D)
def DarknetConv2D(*args, **kwargs):
    """Wrapper to set Darknet parameters for Convolution2D."""
    darknet_conv_kwargs = {'kernel_regularizer': l2(5e-4)}  # 权重正则化（防止过拟合）
     # 填充策略：若步长为(2,2)，使用'valid'填充（手动填充1像素）；否则'same'
    darknet_conv_kwargs['padding'] = 'valid' if kwargs.get('strides')==(2,2) else 'same'
    darknet_conv_kwargs.update(kwargs)  # 合并用户传入的参数
    return Conv2D(*args, **darknet_conv_kwargs)

def DarknetConv2D_BN_Leaky(*args, **kwargs):
    """Darknet Convolution2D followed by BatchNormalization and LeakyReLU."""
    no_bias_kwargs = {'use_bias': False}  # 卷积层不使用偏置（因后续有BN层）
    no_bias_kwargs.update(kwargs)
    return compose(
        DarknetConv2D(*args, **no_bias_kwargs),  # 卷积层（无偏置）
        BatchNormalization(), # 批量归一化
        LeakyReLU(alpha=0.1)) # LeakyReLU激活（α=0.1）

def resblock_body(x, num_filters, num_blocks):
    '''A series of resblocks starting with a downsampling Convolution2D'''
    # Darknet uses left and top padding instead of 'same' mode
    # Darknet使用左/上填充替代'same'模式（手动填充1像素）
    x = ZeroPadding2D(((1,0),(1,0)))(x)   # 左右填充(1,0)，上下填充(1,0)
    x = DarknetConv2D_BN_Leaky(num_filters, (3,3), strides=(2,2))(x)  # 下采样（步长2，尺寸减半）
    for i in range(num_blocks):
        # 残差单元：1x1降维 → 3x3升维 → 残差连接
        y = compose(
                DarknetConv2D_BN_Leaky(num_filters//2, (1,1)),  # 1x1卷积降维（通道数减半）
                DarknetConv2D_BN_Leaky(num_filters, (3,3)))(x)  # 3x3卷积恢复通道数
        x = Add()([x,y])  # 残差连接（x + y）
    return x

def darknet_body(x):
    '''Darknent body having 52 Convolution2D layers'''
    x = DarknetConv2D_BN_Leaky(32, (3,3))(x)  # 初始卷积（32通道）
    x = resblock_body(x, 64, 1) # 残差块（输出64通道，1个残差单元）
    x = resblock_body(x, 128, 2)   # 残差块（输出128通道，2个残差单元）
    x = resblock_body(x, 256, 8)  # 残差块（输出256通道，8个残差单元）
    x = resblock_body(x, 512, 8)  # 残差块（输出512通道，8个残差单元）
    x = resblock_body(x, 1024, 4) # 残差块（输出1024通道，4个残差单元）
    return x

def make_last_layers(x, num_filters, out_filters):
    '''6 Conv2D_BN_Leaky layers followed by a Conv2D_linear layer'''
    # 前6层：卷积→BN→LeakyReLU（用于特征提取）
    x = compose(
            DarknetConv2D_BN_Leaky(num_filters, (1,1)), # 1x1卷积（通道数调整）
            DarknetConv2D_BN_Leaky(num_filters*2, (3,3)),  # 3x3卷积（特征融合）
            DarknetConv2D_BN_Leaky(num_filters, (1,1)),
            DarknetConv2D_BN_Leaky(num_filters*2, (3,3)),
            DarknetConv2D_BN_Leaky(num_filters, (1,1)))(x)
        # 最后一层：卷积输出预测结果（无激活，线性层）
    y = compose(
            DarknetConv2D_BN_Leaky(num_filters*2, (3,3)), # 3x3卷积
            DarknetConv2D(out_filters, (1,1)))(x) # 1x1卷积（输出通道数=out_filters）
    return x, y


def yolo_body(inputs, num_anchors, num_classes):
    """Create YOLO_V3 model CNN body in Keras."""
    # 骨干网络（Darknet-53）
    darknet = Model(inputs, darknet_body(inputs))
    # 第一尺度预测（大目标）：从Darknet输出直接预测
    x, y1 = make_last_layers(darknet.output, 512, num_anchors*(num_classes+5))

    # 第二尺度预测（中目标）：上采样后与Darknet中间层特征融合
    x = compose(
            DarknetConv2D_BN_Leaky(256, (1,1)),  # 1x1卷积降维
            UpSampling2D(2))(x)  # 上采样（尺寸×2）
    x = Concatenate()([x,darknet.layers[152].output]) # 特征融合（当前层+中间层）
    x, y2 = make_last_layers(x, 256, num_anchors*(num_classes+5))

    # 第三尺度预测（小目标）：再次上采样并与更浅层特征融合
    x = compose(
            DarknetConv2D_BN_Leaky(128, (1,1)),
            UpSampling2D(2))(x)
    x = Concatenate()([x,darknet.layers[92].output])
    x, y3 = make_last_layers(x, 128, num_anchors*(num_classes+5))

    return Model(inputs, [y1,y2,y3])  # 输出三尺度预测结果

def tiny_yolo_body(inputs, num_anchors, num_classes):
    '''Create Tiny YOLO_v3 model CNN body in keras.'''
    # 浅层骨干网络（减少层数以提升速度）
    x1 = compose(
            DarknetConv2D_BN_Leaky(16, (3,3)),
            MaxPooling2D(pool_size=(2,2), strides=(2,2), padding='same'),  # 下采样
            DarknetConv2D_BN_Leaky(32, (3,3)),
            MaxPooling2D(pool_size=(2,2), strides=(2,2), padding='same'),
            DarknetConv2D_BN_Leaky(64, (3,3)),
            MaxPooling2D(pool_size=(2,2), strides=(2,2), padding='same'),
            DarknetConv2D_BN_Leaky(128, (3,3)),
            MaxPooling2D(pool_size=(2,2), strides=(2,2), padding='same'),
            DarknetConv2D_BN_Leaky(256, (3,3)))(inputs)  # 输出256通道特征图
    x2 = compose(
            MaxPooling2D(pool_size=(2,2), strides=(2,2), padding='same'), # 下采样
            DarknetConv2D_BN_Leaky(512, (3,3)),
            MaxPooling2D(pool_size=(2,2), strides=(1,1), padding='same'), # 特殊步长（保持尺寸）
            DarknetConv2D_BN_Leaky(1024, (3,3)),
            DarknetConv2D_BN_Leaky(256, (1,1)))(x1) # 输出256通道特征图
    
    # 第一尺度预测（大目标）
    y1 = compose(
            DarknetConv2D_BN_Leaky(512, (3,3)),
            DarknetConv2D(num_anchors*(num_classes+5), (1,1)))(x2)

    # 第二尺度预测（小目标）：上采样后与x1特征融合
    x2 = compose(
            DarknetConv2D_BN_Leaky(128, (1,1)),
            UpSampling2D(2))(x2)  # 上采样（尺寸×2）
    y2 = compose(
            Concatenate(), # 融合x2（上采样后）和x1（浅层特征）
            DarknetConv2D_BN_Leaky(256, (3,3)),
            DarknetConv2D(num_anchors*(num_classes+5), (1,1)))([x2,x1])

    return Model(inputs, [y1,y2])  # 输出两尺度预测结果


def yolo_head(feats, anchors, num_classes, input_shape, calc_loss=False):
    """Convert final layer features to bounding box parameters."""
    num_anchors = len(anchors)
    # Reshape to batch, height, width, num_anchors, box_params.
     # 将锚点调整为与特征图匹配的形状（广播用）
    anchors_tensor = K.reshape(K.constant(anchors), [1, 1, 1, num_anchors, 2])
    # 生成网格坐标（grid_x, grid_y），对应特征图的每个像素位置
    grid_shape = K.shape(feats)[1:3] # height, width  # 特征图尺寸（height, width）
    grid_y = K.tile(K.reshape(K.arange(0, stop=grid_shape[0]), [-1, 1, 1, 1]),
        [1, grid_shape[1], 1, 1])  # 重复列方向（width）
    grid_x = K.tile(K.reshape(K.arange(0, stop=grid_shape[1]), [1, -1, 1, 1]),
        [grid_shape[0], 1, 1, 1]) # 重复行方向（height）
    grid = K.concatenate([grid_x, grid_y]) # 合并为（width, height, 2）→ 展开后广播
    grid = K.cast(grid, K.dtype(feats))  # 转换数据类型

    # 重塑特征图形状（batch, height, width, num_anchors, 5+num_classes）
    feats = K.reshape(
        feats, [-1, grid_shape[0], grid_shape[1], num_anchors, num_classes + 5])

    # Adjust preditions to each spatial grid point and anchor size.
    # 解码边界框参数（从模型输出到实际坐标）
    box_xy = (K.sigmoid(feats[..., :2]) + grid) / K.cast(grid_shape[::-1], K.dtype(feats)) # 中心坐标（归一化）
    box_wh = K.exp(feats[..., 2:4]) * anchors_tensor / K.cast(input_shape[::-1], K.dtype(feats))  # 宽高（归一化）
    box_confidence = K.sigmoid(feats[..., 4:5]) # 置信度（是否包含目标）
    box_class_probs = K.sigmoid(feats[..., 5:]) # 类别概率（多分类）

    if calc_loss == True:
        return grid, feats, box_xy, box_wh  # 训练时返回中间变量
    return box_xy, box_wh, box_confidence, box_class_probs  # 推理时返回最终参数


def yolo_correct_boxes(box_xy, box_wh, input_shape, image_shape):
    '''Get corrected boxes'''
    # 转换坐标顺序（xy→yx，wh→hw）
    box_yx = box_xy[..., ::-1]
    box_hw = box_wh[..., ::-1]
    # 输入图像与原始图像的尺寸（归一化）
    input_shape = K.cast(input_shape, K.dtype(box_yx))
    image_shape = K.cast(image_shape, K.dtype(box_yx))
    # 计算新尺寸（保持宽高比的最大内接矩形）
    new_shape = K.round(image_shape * K.min(input_shape/image_shape))
    # 计算偏移量（输入尺寸与新尺寸的差异）
    offset = (input_shape-new_shape)/2./input_shape
    # 缩放因子（新尺寸→原始图像尺寸）
    scale = input_shape/new_shape
    # 调整坐标到新尺寸（去除填充）
    box_yx = (box_yx - offset) * scale
    box_hw *= scale
     # 计算边界框的min和max坐标
    box_mins = box_yx - (box_hw / 2.)
    box_maxes = box_yx + (box_hw / 2.)
    boxes =  K.concatenate([
        box_mins[..., 0:1],  # y_min
        box_mins[..., 1:2],  # x_min
        box_maxes[..., 0:1],  # y_max
        box_maxes[..., 1:2]  # x_max
    ])

     # 缩放回原始图像尺寸
    boxes *= K.concatenate([image_shape, image_shape])
    return boxes

# 检测结果评估与非极大值抑制（NMS）​

def yolo_boxes_and_scores(feats, anchors, num_classes, input_shape, image_shape):
    '''Process Conv layer output'''
    box_xy, box_wh, box_confidence, box_class_probs = yolo_head(feats,
        anchors, num_classes, input_shape)
    boxes = yolo_correct_boxes(box_xy, box_wh, input_shape, image_shape)
    boxes = K.reshape(boxes, [-1, 4])
    box_scores = box_confidence * box_class_probs
    box_scores = K.reshape(box_scores, [-1, num_classes])
    return boxes, box_scores


def yolo_eval(yolo_outputs,
              anchors,
              num_classes,
              image_shape,
              max_boxes=20,
              score_threshold=.6,
              iou_threshold=.5):
    """Evaluate YOLO model on given input and return filtered boxes."""
    num_layers = len(yolo_outputs)  # 输出尺度数（3或2）
    anchor_mask = [[6,7,8], [3,4,5], [0,1,2]] if num_layers==3 else [[3,4,5], [1,2,3]]  # 锚点分组
    input_shape = K.shape(yolo_outputs[0])[1:3] * 32  # 模型输入尺寸（416→13,26,52等）
    boxes = []
    box_scores = []
    # 对每个尺度的预测结果解码并过滤
    for l in range(num_layers):
        _boxes, _box_scores = yolo_boxes_and_scores(yolo_outputs[l],
            anchors[anchor_mask[l]], num_classes, input_shape, image_shape)
        boxes.append(_boxes)
        box_scores.append(_box_scores)
    # 合并所有尺度的预测结果
    boxes = K.concatenate(boxes, axis=0)
    box_scores = K.concatenate(box_scores, axis=0)
    # 过滤低置信度框
    mask = box_scores >= score_threshold  # 置信度阈值（>0.6保留）
    max_boxes_tensor = K.constant(max_boxes, dtype='int32')
    boxes_ = []
    scores_ = []
    classes_ = []
    # 对每个类别应用非极大值抑制（NMS）
    for c in range(num_classes):
        # TODO: use keras backend instead of tf.
        # 提取当前类别的有效框和分数
        class_boxes = tf.boolean_mask(boxes, mask[:, c])
        class_box_scores = tf.boolean_mask(box_scores[:, c], mask[:, c])
        # NMS：保留分数最高且不重叠的框
        nms_index = tf.image.non_max_suppression(
            class_boxes, class_box_scores, max_boxes_tensor, iou_threshold=iou_threshold)
        # 收集NMS后的结果
        class_boxes = K.gather(class_boxes, nms_index)
        class_box_scores = K.gather(class_box_scores, nms_index)
        classes = K.ones_like(class_box_scores, 'int32') * c  # 类别标签
        boxes_.append(class_boxes)
        scores_.append(class_box_scores)
        classes_.append(classes)
     # 合并所有类别的结果
    boxes_ = K.concatenate(boxes_, axis=0)
    scores_ = K.concatenate(scores_, axis=0)
    classes_ = K.concatenate(classes_, axis=0)

    return boxes_, scores_, classes_

# 训练标签预处理
def preprocess_true_boxes(true_boxes, input_shape, anchors, num_classes):
    '''Preprocess true boxes to training input format

    Parameters
    ----------
    true_boxes: array, shape=(m, T, 5)
        Absolute x_min, y_min, x_max, y_max, class_id relative to input_shape.
    input_shape: array-like, hw, multiples of 32
    anchors: array, shape=(N, 2), wh
    num_classes: integer

    Returns
    -------
    y_true: list of array, shape like yolo_outputs, xywh are reletive value

    '''
    # 校验类别ID有效性（必须小于num_classes）
    assert (true_boxes[..., 4]<num_classes).all(), 'class id must be less than num_classes'
    num_layers = len(anchors)//3 # default setting  # 输出尺度数（3或2）
    anchor_mask = [[6,7,8], [3,4,5], [0,1,2]] if num_layers==3 else [[3,4,5], [1,2,3]]  # 锚点分组

    # 转换为浮点型和整型数组
    true_boxes = np.array(true_boxes, dtype='float32')
    input_shape = np.array(input_shape, dtype='int32')
    # 计算真实框的中心坐标（xy）和宽高（wh）（归一化到输入尺寸）
    boxes_xy = (true_boxes[..., 0:2] + true_boxes[..., 2:4]) // 2
    boxes_wh = true_boxes[..., 2:4] - true_boxes[..., 0:2]
    true_boxes[..., 0:2] = boxes_xy/input_shape[::-1]  # 归一化到[0,1]（输入尺寸）
    true_boxes[..., 2:4] = boxes_wh/input_shape[::-1]
    # 初始化目标张量y_true（每个尺度的锚点对应一个真实框矩阵）
    m = true_boxes.shape[0]
    grid_shapes = [input_shape//{0:32, 1:16, 2:8}[l] for l in range(num_layers)]   # 各尺度特征图尺寸
    y_true = [np.zeros((m,grid_shapes[l][0],grid_shapes[l][1],len(anchor_mask[l]),5+num_classes),
        dtype='float32') for l in range(num_layers)]

    # Expand dim to apply broadcasting.
    # 遍历每个真实框，匹配最佳锚点并填充y_true
    anchors = np.expand_dims(anchors, 0)  # 调整锚点形状（1, N, 2）
    anchor_maxes = anchors / 2. # 锚点半宽高
    anchor_mins = -anchor_maxes
    valid_mask = boxes_wh[..., 0]>0 # 过滤无效框（宽或高为0）

    for b in range(m):  # 遍历批次中的每个样本
        # Discard zero rows.
        wh = boxes_wh[b, valid_mask[b]] # 当前样本的有效框宽高
        if len(wh)==0: continue # 无有效框则跳过
        # Expand dim to apply broadcasting.
        # 扩展维度以广播计算IoU
        wh = np.expand_dims(wh, -2)  # 形状（n, 1, 2）
        box_maxes = wh / 2. # 真实框半宽高
        box_mins = -box_maxes

        # 计算真实框与所有锚点的IoU
        intersect_mins = np.maximum(box_mins, anchor_mins)
        intersect_maxes = np.minimum(box_maxes, anchor_maxes)
        intersect_wh = np.maximum(intersect_maxes - intersect_mins, 0.)
        intersect_area = intersect_wh[..., 0] * intersect_wh[..., 1]
        box_area = wh[..., 0] * wh[..., 1]
        anchor_area = anchors[..., 0] * anchors[..., 1]
        iou = intersect_area / (box_area + anchor_area - intersect_area)

        # 为每个真实框找到最佳匹配锚点（IoU最大的）
        best_anchor = np.argmax(iou, axis=-1)

        # 填充y_true：标记匹配的锚点位置为正样本
        for t, n in enumerate(best_anchor): # 遍历每个有效框
            for l in range(num_layers): # 遍历每个尺度
                if n in anchor_mask[l]: # 若锚点属于当前尺度的组
                    i = np.floor(true_boxes[b,t,0]*grid_shapes[l][1]).astype('int32') # 特征图x坐标
                    j = np.floor(true_boxes[b,t,1]*grid_shapes[l][0]).astype('int32') # 特征图y坐标
                    k = anchor_mask[l].index(n)  # 锚点在组内的索引
                    c = true_boxes[b,t, 4].astype('int32') # 类别ID
                    # 填充边界框坐标（tx, ty, tw, th）和置信度、类别概率
                    y_true[l][b, j, i, k, 0:4] = true_boxes[b,t, 0:4]
                    y_true[l][b, j, i, k, 4] = 1  # 置信度（目标存在）
                    y_true[l][b, j, i, k, 5+c] = 1 # 类别概率（独热编码）

    return y_true


def box_iou(b1, b2):
    '''Return iou tensor

    Parameters
    ----------
    b1: tensor, shape=(i1,...,iN, 4), xywh
    b2: tensor, shape=(j, 4), xywh

    Returns
    -------
    iou: tensor, shape=(i1,...,iN, j)

    '''

    # Expand dim to apply broadcasting.
    b1 = K.expand_dims(b1, -2)
    b1_xy = b1[..., :2]
    b1_wh = b1[..., 2:4]
    b1_wh_half = b1_wh/2.
    b1_mins = b1_xy - b1_wh_half
    b1_maxes = b1_xy + b1_wh_half

    # Expand dim to apply broadcasting.
    b2 = K.expand_dims(b2, 0)
    b2_xy = b2[..., :2]
    b2_wh = b2[..., 2:4]
    b2_wh_half = b2_wh/2.
    b2_mins = b2_xy - b2_wh_half
    b2_maxes = b2_xy + b2_wh_half

    intersect_mins = K.maximum(b1_mins, b2_mins)
    intersect_maxes = K.minimum(b1_maxes, b2_maxes)
    intersect_wh = K.maximum(intersect_maxes - intersect_mins, 0.)
    intersect_area = intersect_wh[..., 0] * intersect_wh[..., 1]
    b1_area = b1_wh[..., 0] * b1_wh[..., 1]
    b2_area = b2_wh[..., 0] * b2_wh[..., 1]
    iou = intersect_area / (b1_area + b2_area - intersect_area)

    return iou

# 损失函数计算
def yolo_loss(args, anchors, num_classes, ignore_thresh=.5, print_loss=False):
    '''Return yolo_loss tensor

    Parameters
    ----------
    yolo_outputs: list of tensor, the output of yolo_body or tiny_yolo_body
    y_true: list of array, the output of preprocess_true_boxes
    anchors: array, shape=(N, 2), wh
    num_classes: integer
    ignore_thresh: float, the iou threshold whether to ignore object confidence loss

    Returns
    -------
    loss: tensor, shape=(1,)

    '''
    num_layers = len(anchors)//3 # 输出尺度数（标准版3层，Tiny版2层）
    yolo_outputs = args[:num_layers]# 模型各尺度的预测输出（如[y1, y2, y3]或[y1, y2]）
    y_true = args[num_layers:]# 真实标签张量（与yolo_outputs一一对应）
     # 锚点分组掩码：标准版3层对应锚点分组[[6,7,8],[3,4,5],[0,1,2]]，Tiny版2层对应[[3,4,5],[1,2,3]]
    anchor_mask = [[6,7,8], [3,4,5], [0,1,2]] if num_layers==3 else [[3,4,5], [1,2,3]] 
    input_shape = K.cast(K.shape(yolo_outputs[0])[1:3] * 32, K.dtype(y_true[0])) # 模型输入尺寸
    grid_shapes = [K.cast(K.shape(yolo_outputs[l])[1:3], K.dtype(y_true[0])) for l in range(num_layers)] # 各尺度特征图尺寸
    loss = 0   # 总损失初始化为0
    m = K.shape(yolo_outputs[0])[0]  # 批次大小（张量）
    mf = K.cast(m, K.dtype(yolo_outputs[0]))  # 转换为浮点型

     # 遍历每个尺度计算损失
    for l in range(num_layers):
        # 提取当前尺度的正样本掩码、真实类别概率
        object_mask = y_true[l][..., 4:5]  # 正样本掩码（1表示有目标，0表示无）
        true_class_probs = y_true[l][..., 5:] # 真实类别概率（独热编码）

        # 解码模型输出（获取用于计算损失的中间变量）
        grid, raw_pred, pred_xy, pred_wh = yolo_head(yolo_outputs[l],
             anchors[anchor_mask[l]], num_classes, input_shape, calc_loss=True)
        pred_box = K.concatenate([pred_xy, pred_wh])  # 模型预测的边界框（未归一化）

        # Darknet raw box to calculate loss.
        raw_true_xy = y_true[l][..., :2]*grid_shapes[l][::-1] - grid # 真实坐标偏移量（未激活）
        raw_true_wh = K.log(y_true[l][..., 2:4] / anchors[anchor_mask[l]] * input_shape[::-1]) # 真实宽高对数偏移量
        # 避免log(0)（无目标时，真实宽高设为1，对数为0）
        raw_true_wh = K.switch(object_mask, raw_true_wh, K.zeros_like(raw_true_wh)) # avoid log(0)=-inf
        # 损失缩放因子（宽高损失更重要，权重更高）
        box_loss_scale = 2 - y_true[l][...,2:3]*y_true[l][...,3:4]

        # 构建忽略掩码（忽略与真实框IoU过高的负样本）
        ignore_mask = tf.TensorArray(K.dtype(y_true[0]), size=1, dynamic_size=True)
        object_mask_bool = K.cast(object_mask, 'bool')  # 转换为布尔型
        # 定义循环体：遍历每个样本，计算其与真实框的最大IoU，决定是否忽略
        def loop_body(b, ignore_mask):
            # 提取当前样本的真实框（仅正样本）：形状为(num_true_boxes, 4)
            true_box = tf.boolean_mask(y_true[l][b,...,0:4],# 当前样本的所有锚点的真实框坐标
                                        object_mask_bool[b,...,0]  # 正样本掩码（过滤无目标的锚点）
                                        )
            # 计算当前样本所有预测框与真实框的IoU：形状为(num_anchors, num_true_boxes)
            iou = box_iou(pred_box[b], true_box)
            # 取每个锚点与所有真实框的最大IoU：形状为(num_anchors,)
            best_iou = K.max(iou, axis=-1)
            # 生成当前样本的忽略掩码：若最大IoU < ignore_thresh，则标记为1（忽略），否则0（不忽略）
            # 注：负样本（object_mask=0）若与真实框IoU过高，可能被误判为目标，需忽略其置信度损失
            ignore_mask = ignore_mask.write(b,  # 写入第b个样本的位置
                                            K.cast(best_iou<ignore_thresh,
                                            K.dtype(true_box))   # 布尔值转换为数值
                                            )
            return b+1, ignore_mask  # 样本索引+1，更新忽略掩码
        # 执行循环：遍历所有样本（b从0到m-1）
        _, ignore_mask = K.control_flow_ops.while_loop(lambda b,*args: b<m, # 终止条件：b >= m时停止
                                                       loop_body,  # 循环体函数
                                                       [0, ignore_mask])  # 初始参数：b=0，初始忽略掩码
         # 将TensorArray转换为张量，并扩展维度以匹配广播需求
        ignore_mask = ignore_mask.stack()  # 形状为(batch,)
        ignore_mask = K.expand_dims(ignore_mask, -1)  # 形状为(batch, 1)（后续与其他张量广播）

        # K.binary_crossentropy is helpful to avoid exp overflow.
        # -------------------------
        # 计算各部分损失
        # -------------------------
        # 坐标损失（xy_loss）：仅正样本参与，使用二元交叉熵
        # raw_true_xy是真实偏移量（未激活），raw_pred[...,0:2]是预测偏移量（未激活）
        # box_loss_scale用于加权（小框损失更重要）
        xy_loss = (object_mask # 仅正样本（1的位置有效）
                    * box_loss_scale # 宽高相关的加权因子
                    * K.binary_crossentropy(# 二元交叉熵（预测偏移量 vs 真实偏移量）
                                            raw_true_xy # 真实偏移量（未激活）
                                            , raw_pred[...,0:2],  # 预测偏移量（未激活）
                                              from_logits=True) # 输入是logits（未经过Sigmoid激活）
                                            )
        # 宽高损失（wh_loss）：仅正样本参与，使用均方误差（MSE），加权后取半
        # raw_true_wh是真实对数偏移量，raw_pred[...,2:4]是预测对数偏移量
        wh_loss = (object_mask # 仅正样本（1的位置有效）
                   * box_loss_scale  # 宽高相关的加权因子
                    * 0.5  # 取半（与MSE的1/2项对应，简化计算）
                      * K.square(raw_true_wh-raw_pred[...,2:4]) # 平方误差
                      )
        # 置信度损失（confidence_loss）：正负样本均参与
        # 正样本：目标存在的置信度（目标为1）
        # 负样本：目标不存在的置信度（目标为0），但忽略高IoU的负样本（通过ignore_mask）
        confidence_loss = (object_mask # 真实值（1）
                            * K.binary_crossentropy(object_mask, raw_pred[...,4:5], from_logits=True)+ \
            (1-object_mask) * K.binary_crossentropy(object_mask, raw_pred[...,4:5], from_logits=True) * ignore_mask)
        # 类别损失（class_loss）：仅正样本参与，使用二元交叉熵（多分类视为多个二分类）
        # true_class_probs是真实类别独热编码，raw_pred[...,5:]是预测类别logits
        class_loss = object_mask * K.binary_crossentropy(true_class_probs, raw_pred[...,5:], from_logits=True)

        xy_loss = K.sum(xy_loss) / mf
        wh_loss = K.sum(wh_loss) / mf
        confidence_loss = K.sum(confidence_loss) / mf
        class_loss = K.sum(class_loss) / mf
         # 累加到总损失
        loss += xy_loss + wh_loss + confidence_loss + class_loss
        # 调试模式：打印各损失分量和忽略掩码的统计量
        if print_loss:
            loss = tf.Print(loss, [loss, xy_loss, wh_loss, confidence_loss, class_loss, K.sum(ignore_mask)], message='loss: ')
    # 调试模式：打印各损失分量和忽略掩码的统计量
    return loss
