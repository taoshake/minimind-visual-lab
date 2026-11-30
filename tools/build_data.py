"""用 Python 标准库重新生成实验室随附的源码、词表和训练语料。"""

import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "visual_lab" / "js" / "data"


def write_data(filename, key, data, description):
    # 外部经典脚本可直接通过 file:// 读取。显式换行使同一输入在各平台生成相同字节。
    payload = json.dumps(data, ensure_ascii=False, indent=2)
    script = (
        f"// {description}。由 tools/build_data.py 生成。\n"
        "globalThis.MM_DATA = globalThis.MM_DATA || {};\n"
        f"globalThis.MM_DATA.{key} = {payload};\n"
    )
    (OUTPUT / filename).write_bytes(script.encode("utf-8"))


def source_files():
    paths = [
        ROOT / "README.md",
        ROOT / "MiniMind源码精读.md",
        ROOT / "eval_llm.py",
        ROOT / "model" / "tokenizer.json",
        ROOT / "model" / "tokenizer_config.json",
    ]
    for directory in ("dataset", "model", "trainer"):
        paths.extend(sorted((ROOT / directory).glob("*.py")))
    return {
        path.relative_to(ROOT).as_posix(): {"lines": path.read_text(encoding="utf-8").splitlines()}
        for path in paths
    }


def tokenizer_data():
    tokenizer = json.loads((ROOT / "model/tokenizer.json").read_text(encoding="utf-8"))
    config = json.loads((ROOT / "model/tokenizer_config.json").read_text(encoding="utf-8"))
    model = tokenizer["model"]
    pre = tokenizer["pre_tokenizer"]
    if not (model["type"] == "BPE" and pre["type"] == "ByteLevel"
            and pre["use_regex"] and not pre["add_prefix_space"]
            and tokenizer["normalizer"] is None and tokenizer["post_processor"] is None):
        raise ValueError("分词流程已变化，请核对 js/tokenizer/bpe.js 后重新生成。")
    return {
        "vocab": model["vocab"],
        "merges": model["merges"],
        "added_tokens": tokenizer["added_tokens"],
        "pre_tokenizer": pre,
        "config": config,
    }


# 长短句交替，重复出现人物和地点，便于在小语料上观察续写。
FIELD_NOTES = """清早，小禾推开木窗。昨夜的雨把石阶洗得很亮。她穿上鞋，带着本子走到院子里。青石上留着一行小脚印，到了墙根就消失了。小禾没有写下猫的名字，只画了四个梅花似的小印子。等到傍晚，隔壁的狸花猫从墙头跳下来，恰好踏在那块湿泥上。她把两个印子画在一起，比了比宽窄。

星期二，小禾把一只空碗放在院子中央。雨从屋檐落下，有的打在石板上，有的恰好落进碗里。雨停以后，她沿着水面在碗边贴上一片纸。第二天太阳很好，等她吃过晚饭再来看，水面已经低于那片纸。她想知道风有没有帮忙，于是找来两只一样的碗，一只放在墙角，一只放在风口。

老林开了一间小小的修车铺。开门以前，他先把门口的木箱翻过来，当作给客人等候的凳子。一辆车骑过来，轮子每转一圈就响一次。老林让小禾听了两圈，指着气门的位置做了记号。原来挡泥板蹭到了轮胎旁边的一小块橡皮。车修好了，木箱上还坐着一个认真听故事的人。

沿着菜地往东走，有一条很浅的小河。上游的水贴着石头走，下游的水绕着芦苇转。小禾把落叶轻轻放在水面，跟着它走了十步。叶子在弯道停住，又搭上一股水漂向桥洞。回去画地图时，她在同一条河上画了三支长短不同的箭头。箭头都朝下游，长短却留下了水流快慢的区别。

厨房的玻璃上起了雾。小禾用手指画了一个圆，圆里的花盆马上清楚起来。过了一会儿，那个圆又渐渐模糊。锅里的汤还在冒热气，窗边的玻璃摸着却冷。她又拿了一把凉勺子，放到锅口上方。勺子背上很快出现小水珠，聚在一起，摇了一下便滴回锅里。

周末的集市上有两家卖豆子的摊子。一家用高而窄的玻璃瓶，另一家用矮而宽的竹筒。小禾本以为瓶子里更多，摊主递给她一只相同的小杯。她把两份豆子分别倒出来数，居然都是六杯。回家的路上，她把本子上的“看上去更多”划掉，换成了“用同一只杯子量过”。

秋天的操场上，旗子的一角指向教学楼。小禾伸出手指，只感觉到一点凉意。她从书包里找出一根棉线，系在树枝上。风一来，棉线也朝教学楼飘。到了操场的另一边，楼角挡住了风，棉线便垂了下来。她在草图的两个位置各画了一支箭，顺手记下观察时站在哪里。

傍晚，奶奶把白豆放在干净的湿布里。小禾问明天会长出什么，奶奶请她每天同一时候来看。第一天，豆皮鼓了起来。第二天，一粒豆子的裂口伸出细白的尖。第三天，另外两粒也冒出了尖。小禾把日子排成三格，每格只画当天看见的样子，给还没有变化的豆子也留了位置。

冬日的清晨，广场东边的长椅还在阴影里。小禾把一支短铅笔竖在纸上，沿着影子画了一条线。午饭后她拿着同一张纸回到原处，对准早晨记下的方向，又画了一条线。第二条线短了，方向也偏了。她想再等一等，好看看傍晚的第三条线会指向花坛，还是指向门口的邮筒。

邮局的窗台上摆了一盒旧明信片。小禾挑出画着小河的那张，写给住在山另一边的朋友。她写下雨后的脚印、绕过桥洞的落叶，还问朋友那里的豆子是否发了芽。过了十天，回信夹在早报中间。朋友画了两座山，一朵贴近山顶的云，和窗边一株刚长出嫩叶的小豆苗。"""

DIALOGUES = [
    ("窗上的小水珠是哪来的？", "锅里的水蒸气碰到较冷的玻璃，凝结成了小水珠。"),
    ("怎么比较两个瓶子里豆子的多少？", "用同一只杯子分别量一量，再比较各能装满几杯。"),
    ("我应该怎样记录种子发芽？", "每天同一时候看看种子，把日期和看见的变化画在一起。"),
    ("一片叶子能告诉我水往哪儿流吗？", "轻轻把叶子放在水面上，看看它从哪里出发，又经过哪里。"),
    ("这句话的下一个词是什么？我爱", "可以接“数学”，也可以接“音乐”。前文会影响接下来哪个词更合适。"),
    ("小禾为什么只画脚印？", "她当时只看见脚印。等看到猫留下新印子，她才有机会比较。"),
]


def corpus_data(sources):
    # 取本仓库导读里的完整讲解段落，保留原句。标题、代码、公式块和表格不混入正文。
    guide = []
    fenced = False
    for line in sources["MiniMind源码精读.md"]["lines"]:
        if line.startswith("```"):
            fenced = not fenced
        if not fenced and len(line) >= 100 and re.match(r"^[\u4e00-\u9fff]", line):
            guide.append(line.replace("`", "").replace("**", ""))
    data = {
        "datasets": [
            {"id": "field-notes", "title": "小禾的观察手记", "text": FIELD_NOTES},
            {"id": "source-reading", "title": "源码课堂 · 仓库导读节选", "text": "\n\n".join(guide)},
        ],
        "dialogues": [
            {"messages": [{"role": "user", "content": question},
                          {"role": "assistant", "content": answer}]}
            for question, answer in DIALOGUES
        ],
    }
    size = sum(len(item["text"]) for item in data["datasets"])
    if not 5000 <= size <= 20000:
        raise ValueError(f"内置语料应有五千至两万字，当前为 {size} 个字符。")
    return data


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sources = source_files()
    tokenizer = tokenizer_data()
    corpus = corpus_data(sources)
    write_data("source_snippets.js", "sources", sources, "源码全文按行存放，下标 0 对应源码第 1 行")
    write_data("tokenizer_data.js", "tokenizer", tokenizer, "MiniMind 原始词表、按优先级排列的合并规则及聊天配置")
    write_data("corpus.js", "corpus", corpus, "本地训练用的小禾手记、项目导读节选和对话")
    size = sum(len(item["text"]) for item in corpus["datasets"])
    print(f"已生成 {len(sources)} 个源码文件、{len(tokenizer['vocab'])} 个词元、"
          f"{len(tokenizer['merges'])} 条合并规则、{size} 个语料字符和 {len(DIALOGUES)} 段对话。")


if __name__ == "__main__":
    main()
