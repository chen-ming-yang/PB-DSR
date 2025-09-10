import re

def parse_line(line):
    # 使用正则表达式提取 target 和 predict 的数字
    # 例如匹配 tensor([9], device='cuda:0') 中的 9
    pattern = r"Target is tensor\(\[(\d+)\], device='cuda:\d+'\), predict is tensor\(\[(\d+)\], device='cuda:\d+'\)"
    match = re.match(pattern, line.strip())
    if match:
        target = int(match.group(1))
        predict = int(match.group(2))
        if target == 10 and predict == 10:
            return target, predict
        print(f"target is {target}, predict is {predict}")
        return target, predict
    else:
        return None, None

def compute_accuracy_from_file(filename):
    total = 0
    correct = 0
    with open(filename, 'r') as f:
        for line in f:
            target, predict = parse_line(line)
            if target is not None and predict is not None:
                if target == 10 and predict == 10:
                    continue
                total += 1
                if target == predict:
                    correct += 1
    if total == 0:
        return 0.0
    print(f"total is {total}")
    return correct / total

if __name__ == "__main__":
    filename = "/root/lanyun-tmp/PB-DSR/wsy/classification_result.txt"  # 替换成你的文件名
    accuracy = compute_accuracy_from_file(filename)
    print(f"Accuracy: {accuracy*100:.2f}%")
