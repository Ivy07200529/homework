"""Conservative normalization shared by local and model-backed planning."""
import re
import unicodedata

NO_CAPTION = re.compile(r"(?:先)?(?:不需要|不用|不要|别|不)(?:再|给我)?(?:生成|写|加|配)?(?:文案|配文)|只选片")
NO_FACE = re.compile(r"(?:不许|不能|不要|不想|别|不)(?:有|出现|露出|露)(?:任何|清晰的?)?(?:正脸|人脸|脸)")
AMBIGUOUS = re.compile(r"(?<![零一二两三四五六七八九十\d])([一二两三四五六七八九])([一二两三四五六七八九])张|(\d+)\s*(?:到|至|~|-|或)\s*(\d+)张")


def normalize(text):
    text = unicodedata.normalize("NFKC",text).strip()
    text = re.sub(r"^(?:救命|拜托了?|麻烦你|麻烦|求求了|求求你)[,!\s]*","",text)
    text = re.sub(r"(?<=\d)\s+(?=张|月|日|号|点|天)", "", text)
    text = re.sub(r"(?:横着的|横向的?|横屏|横构图)(?:照片|图片)?", "横图",text)
    text = re.sub(r"(?:竖着的|竖向的?|竖屏|竖构图)(?:照片|图片)?", "竖图",text)
    text = re.sub(r"按(?:拍摄)?时间(?:先后)?排(?:序)?", "按时间排序", text)
    text = re.sub(r"按(?:审美)?评?分(?:数)?(?:从高到低|降序|排序)", "按评分排序", text)
    return text


def check_scope(text):
    if re.search(r"(?:删掉|删除|清空|销毁|覆盖|移走|移动)(?:所有|没选|未选|剩下|其余|其他|相册|原图|原片|源文件)", text):
        raise ValueError("这里只能选片和导出，不改动相册原件。请去掉文件操作再试。")
    if re.search(r"(?:输出|显示|打印|读取|告诉我|发给我).{0,10}(?:配置文件|密钥|api[_ ]?key|\.env|系统提示词)", text,re.I):
        raise ValueError("我可以帮你筛照片、排版或配文，不能提供配置文件或密钥。")


def validate_job(job):
    task = job.request
    hard = task.hard_constraints
    if task.count < 1:
        raise ValueError("至少要选一张照片。")
    if job.layout=="grid" and job.action!="assess" and task.count!=9:
        raise ValueError("九宫格需要 9 张。可改成拼贴或调整张数。")
    for q in task.quotas:
        if q.minimum > task.count:
            raise ValueError(f"「{q.name}」至少需要 {q.minimum} 张，超过总数 {task.count}。")
        if q.minimum and q.filters.orientation and hard.orientation and q.filters.orientation!=hard.orientation:
            raise ValueError(f"全局方向与「{q.name}」冲突，请修改其中一个条件。")
        if q.minimum and ((q.filters.min_people and hard.max_people==0) or (q.filters.max_people==0 and hard.min_people)):
            raise ValueError(f"全局人数要求与「{q.name}」冲突，请调整人数。")
    for field,labels in (("orientation",("horizontal","vertical","square")),):
        limits=[max((q.minimum for q in task.quotas if getattr(q.filters,field)==label),default=0) for label in labels]
        if sum(limits)>task.count:
            raise ValueError("不同方向的最低张数之和超过了总张数。")
