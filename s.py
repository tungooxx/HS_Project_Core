from videoswin.backbone import VideoSwinBackbone
from videoswin.model import VideoSwinB
backbone = VideoSwinB(
    include_top=False,
    include_rescaling=True,
    input_shape=(32, 224, 224, 3),
    window_size=(16, 7, 7),
)
backbone.load_weights(
    'videoswin_base_something_something_v2.weights.h5'
)
backbone.trainable=False

inputs = backbone.input
x = backbone(inputs)
x = keras.layers.GlobalAveragePooling3D(name="avg_pool")(x)
outputs = layers.Dense(
    len(class_folders),
    dtype="float32",
    activation=None
)(x)
model = keras.Model(inputs, outputs)
