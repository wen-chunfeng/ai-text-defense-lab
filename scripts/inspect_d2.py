from transformers import AutoConfig

MODEL_NAME = "yuchuantian/AIGC_detector_zhv3"

print("=" * 60)
print("D2 模型标签配置检查")
print("=" * 60)

config = AutoConfig.from_pretrained(MODEL_NAME)

print("模型名称：", MODEL_NAME)
print("num_labels：", config.num_labels)
print("id2label：", config.id2label)
print("label2id：", config.label2id)
print("architectures：", config.architectures)

print("=" * 60)
print("检查完成")
print("=" * 60)
