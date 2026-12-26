"""결과 저장"""
import json
import platform
import time
from pathlib import Path



def setup_korean_font(font_path):
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    if Path(font_path).exists():
        font_manager.fontManager.addfont(str(font_path))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font_path)).get_name()
    plt.rcParams["axes.unicode_minus"] = False


def bar(df, cols, title, path, ylim=(0, 1)):
    import matplotlib.pyplot as plt
    ax = df[cols].plot.bar(figsize=(max(6, len(df) * 1.6), 4), rot=0, width=0.75)
    ax.set_title(title); ax.set_ylim(*ylim); ax.grid(axis="y", alpha=0.3); ax.set_xlabel("")
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", fontsize=8)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


class Recorder:

    def __init__(self, cfg):
        self.cfg = cfg
        self.dir = Path(cfg.result_dir)
        (self.dir / "figures").mkdir(parents=True, exist_ok=True)
        self.sections = []
        self.written = set()

    def add(self, key, title, df, note="", raw=None, fig_cols=None):
        df.to_csv(self.dir / f"{key}.csv", encoding="utf-8-sig")
        self.written.add(f"{key}.csv")
        if raw is not None:
            raw.to_csv(self.dir / f"{key}_raw.csv", index=False, encoding="utf-8-sig")
            self.written.add(f"{key}_raw.csv")
        if fig_cols:
            bar(df, [c for c in fig_cols if c in df.columns], title, self.dir / "figures" / f"{key}.png")
            self.written.add(f"figures/{key}.png")
        self.sections = [s for s in self.sections if s[0] != key] + [(key, title, df, note)]
        return df

    def write_summary(self, extra=None):
        lines = ["# CHAJDA 실험 결과 요약", "",
                 f"- 실행 시각: {time.strftime('%Y-%m-%d %H:%M:%S')}",
                 f"- 환경: Python {platform.python_version()}",
                 f"- 모델: chat={self.cfg.chat_model}, judge={self.cfg.judge_model}, embed={self.cfg.embed_model}, "
                 f"reranker={self.cfg.reranker_model if self.cfg.use_reranker else '미사용'}", ""]
        for k, v in (extra or {}).items():
            lines.append(f"- {k}: {v}")
        for key, title, df, note in self.sections:
            lines += ["", f"## {title}", ""]
            if note:
                lines += [note, ""]
            lines.append(df.to_markdown(floatfmt=".3f"))
        stale = self.stale_files()
        if stale:
            lines += ["", "## 이번 실행에서 다시 만들지 않은 파일", "",
                      "아래 파일은 이전 실행에서 남은 결과입니다. 이번 결과로 읽지 마세요.", ""]
            lines += [f"- {f}" for f in stale]
            print(f"이전 실행에서 남은 결과 파일 {len(stale)}개 (summary.md 끝에 목록): {stale[:5]}")
        path = self.dir / "summary.md"
        path.write_text("\n".join(lines), encoding="utf-8")
        (self.dir / "config.json").write_text(json.dumps(
            {k: str(v) for k, v in vars(self.cfg).items()}, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def stale_files(self):
        found = [p.relative_to(self.dir).as_posix() for p in self.dir.rglob("*") if p.suffix in (".csv", ".png")]
        return sorted(f for f in found if f not in self.written)
