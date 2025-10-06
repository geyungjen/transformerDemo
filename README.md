# transformerDemo
i
Setup:
Assuming you have modern Python 3
pip -m venv transformer
. ./trsnaformer/bin/activate
pip install -U pip
pip install -U numpy
pip install -U tensorflow

Run:

Training:

python transformer_tf_demo_v2.py --epochs 200 --inp "hello world" --tgt "this is a test" --save-path toy_transformer.weights.h5

Inference:

python transformer_tf_demo_v2.py --epochs 0 --load-path toy_transformer.weights.h5 --inp "hello world"

