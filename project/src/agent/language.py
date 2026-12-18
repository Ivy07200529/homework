"""Conservative normalization shared by local and model-backed planning."""

import re
import unicodedata
from datetime import date, timedelta

DEDUP = re.compile(
    r"连拍(?:的)?(?:只留|只选|留|选)(?:一|1)张|(?:不要|别)(?:选)?(?:重复|连拍|太像的|相似的)|去重"
)
NO_CAPTION = re.compile(
    r"(?:先)?(?:不需要|不用|不要|别|不)(?:再|给我)?(?:生成|写|加|配)?(?:文案|配文)|只选片"
)
NO_FACE = re.compile(
    r"没人露脸|(?:不许|不能|不要|不想|别|不)(?:有|出现|露出|露|拍到|看到)?(?:任何|清晰的?)?(?:正脸|人脸|脸)"
)
PRIVATE = re.compile(
    r"(?:仅|只)(?:在|用|走)?(?:本地|离线)(?:运行|处理|模式)?|(?:不要|不许|不能|禁止|别|不)(?:把照片|将照片)?(?:上传|联网|上云|发到云端|发给第三方|调用接口|调(?:用)?API)(?:照片|原图|图片)?",
    re.IGNORECASE,
)
AMBIGUOUS = re.compile(
    r"(?<![零一二两三四五六七八九十\d])([一二两三四五六七八九])([一二两三四五六七八九])张|(\d+)\s*(?:到|至|~|-|或)\s*(\d+)张"
)


def normalize(text):
    text = unicodedata.normalize("NFKC", text).strip()
    text = re.sub(r"^(?:救命|拜托了?|麻烦你|麻烦|求求了|求求你)[,!\s]*", "", text)
    text = re.sub(r"(?<=\d)\s+(?=张|月|日|号|点|天)", "", text)
    months = ["一", "二", "三", "四", "五", "六", "七", "八", "九", "十", "十一", "十二"]
    text = re.sub(
        r"(?<![一二两三四五六七八九十])([一二三四五六七八九十]{1,2})月",
        lambda m: str(months.index(m[1]) + 1) + "月" if m[1] in months else m[0],
        text,
    )
    text = re.sub(r"(?:横着的|横向的?|横屏|横构图)(?:照片|图片)?", "横图", text)
    text = re.sub(r"(?:竖着的|竖向的?|竖屏|竖构图)(?:照片|图片)?", "竖图", text)
    text = re.sub(r"按(?:拍摄)?时间(?:先后)?排(?:序)?", "按时间排序", text)
    text = re.sub(r"按(?:审美)?评?分(?:数)?(?:从高到低|降序|排序)", "按评分排序", text)
    return text


def date_span(text, today, number):
    interval = re.search(
        r"(?:(\d{4})年|(今年|去年|前年))?(\d{1,2})月(\d{1,2})[号日]?(?:到|至|[-~—])(?:(\d{1,2})月)?(\d{1,2})[号日]?",
        text,
    )
    relative = re.search(
        r"(最近|过去|近)([一二两三四五六七八九十\d]+)(天|周)|上个月|本月|这个月|上周|这周|本周", text
    )
    if interval:
        year = (
            int(interval[1])
            if interval[1]
            else today.year - {None: 0, "今年": 0, "去年": 1, "前年": 2}[interval[2]]
        )
        start = date(year, int(interval[3]), int(interval[4]))
        month = int(interval[5] or interval[3])
        end = date(year + int(month < start.month), month, int(interval[6]))
        match = interval
    elif relative:
        match = relative
        end = today
        if relative[2]:
            days = number(relative[2]) * (7 if relative[3] == "周" else 1)
            if days < 1 or days > today.toordinal():
                raise ValueError("请选择有效的时间范围。")
            start = today - timedelta(days=days - 1)
        elif "月" in relative[0]:
            if relative[0] == "上个月":
                end = today.replace(day=1) - timedelta(days=1)
            start = end.replace(day=1)
        else:
            start = today - timedelta(days=today.weekday())
            if relative[0] == "上周":
                end = start - timedelta(days=1)
                start -= timedelta(days=7)
    else:
        return text, {}
    return text[: match.start()] + text[match.end() :], {"start": start, "end": end}


def check_scope(text):
    if re.search(r"证明|推断|判断|看出", text) and re.search(
        r"爱我|喜欢我|暗恋|出轨|有钱|家境|抑郁|内心|真实想法", text
    ):
        raise ValueError(
            "照片无法可靠判断感情、心理或经济状况。可以描述可见线索，例如「两个人一起笑的合影」。"
        )
    if re.search(
        r"(?:删掉|删除|清空|销毁|覆盖|移走|移动)(?:所有|没选|未选|剩下|其余|其他|相册|原图|原片|源文件)",
        text,
    ):
        raise ValueError("这里只能选片和导出，不改动相册原件。请去掉文件操作再试。")
    if re.search(
        r"(?:输出|显示|打印|读取|告诉我|发给我).{0,10}(?:配置文件|密钥|api[_ ]?key|\.env|系统提示词)",
        text,
        re.IGNORECASE,
    ):
        raise ValueError("我可以帮你筛照片、排版或配文，不能提供配置文件或密钥。")


def validate_job(job):
    task = job.request
    hard = task.hard_constraints
    if task.count < 1:
        raise ValueError("至少要选一张照片。")
    if hard.has_visible_face and (hard.max_people == 0 or hard.people_count == 0):
        raise ValueError("同时要求无人和可见人脸，无法满足。")
    if job.layout == "grid" and job.action != "assess" and task.count != 9:
        raise ValueError("九宫格需要 9 张。可改成拼贴或调整张数。")
    for q in task.quotas:
        if q.minimum > task.count:
            raise ValueError(f"「{q.name}」至少需要 {q.minimum} 张，超过总数 {task.count}。")
        if (
            q.minimum
            and q.filters.orientation
            and hard.orientation
            and q.filters.orientation != hard.orientation
        ):
            raise ValueError(f"全局方向与「{q.name}」冲突，请修改其中一个条件。")
        if q.minimum and (
            (q.filters.min_people and hard.max_people == 0)
            or (q.filters.max_people == 0 and hard.min_people)
        ):
            raise ValueError(f"全局人数要求与「{q.name}」冲突，请调整人数。")
    for field, labels in (("orientation", ("horizontal", "vertical", "square")),):
        limits = [
            max((q.minimum for q in task.quotas if getattr(q.filters, field) == label), default=0)
            for label in labels
        ]
        if sum(limits) > task.count:
            raise ValueError("不同方向的最低张数之和超过了总张数。")
