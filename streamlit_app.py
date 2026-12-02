from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from deployment_utils import (
    BUNDLE_PATH,
    DELIVERY_DIR,
    ROOT,
    load_bundle,
    predict_review,
    topic_keyword_matches,
)


OUTPUTS = ROOT / "outputs"
PHASE3 = OUTPUTS / "phase3_modeling"
PHASE4 = OUTPUTS / "phase4_robustness"
PHASE5 = OUTPUTS / "phase5_explainability"
PHASE6 = OUTPUTS / "phase6_dynamics"
TOPIC = OUTPUTS / "topic_analysis"
Image.MAX_IMAGE_PIXELS = 200_000_000
LOCAL_ROOT = Path(__file__).resolve().parent
LOCAL_BUNDLE = LOCAL_ROOT / "deployment_bundle.joblib"
LOCAL_WEB_ASSETS = LOCAL_ROOT / "web_assets"
FLAT_DEPLOY = (LOCAL_ROOT / "monthly_by_game.csv").exists()
WEB_ASSETS = (
    LOCAL_WEB_ASSETS
    if LOCAL_WEB_ASSETS.exists()
    else DELIVERY_DIR / "web_assets"
)


st.set_page_config(
    page_title="Steam 口碑洞察与推荐预测",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.4rem; padding-bottom: 2rem;}
    [data-testid="stMetricValue"] {color: #0072B2;}
    .small-note {color: #555; font-size: 0.88rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def cached_bundle():
    return load_bundle(LOCAL_BUNDLE if LOCAL_BUNDLE.exists() else BUNDLE_PATH)


@st.cache_data
def load_tables():
    if FLAT_DEPLOY:
        return {
            "game_summary": pd.read_csv(LOCAL_ROOT / "game_summary.csv"),
            "genre_summary": pd.read_csv(LOCAL_ROOT / "genre_summary.csv"),
            "monthly_game": pd.read_csv(LOCAL_ROOT / "monthly_by_game.csv"),
            "monthly_overall": pd.read_csv(LOCAL_ROOT / "monthly_overall.csv"),
            "events": pd.read_csv(LOCAL_ROOT / "patch_event_windows.csv"),
            "event_by_game": pd.read_csv(LOCAL_ROOT / "patch_event_by_game.csv"),
            "event_summary": json.loads(
                (LOCAL_ROOT / "event_summary.json").read_text(encoding="utf-8")
            ),
            "models": pd.read_csv(LOCAL_ROOT / "model_comparison_selected.csv"),
            "scenarios": pd.read_csv(
                LOCAL_ROOT / "cross_game_and_split_summary.csv"
            ),
            "topics": pd.read_csv(LOCAL_ROOT / "topic_summary.csv"),
            "topic_terms": pd.read_csv(
                LOCAL_ROOT / "topic_term_probabilities.csv"
            ),
            "shap_group": pd.read_csv(
                LOCAL_ROOT / "shap_group_contributions.csv"
            ),
        }
    if WEB_ASSETS.exists():
        data_dir = WEB_ASSETS / "data"
        return {
            "game_summary": pd.read_csv(data_dir / "game_summary.csv"),
            "genre_summary": pd.read_csv(data_dir / "genre_summary.csv"),
            "monthly_game": pd.read_csv(data_dir / "monthly_by_game.csv"),
            "monthly_overall": pd.read_csv(data_dir / "monthly_overall.csv"),
            "events": pd.read_csv(data_dir / "patch_event_windows.csv"),
            "event_by_game": pd.read_csv(data_dir / "patch_event_by_game.csv"),
            "event_summary": json.loads(
                (data_dir / "event_summary.json").read_text(encoding="utf-8")
            ),
            "models": pd.read_csv(data_dir / "model_comparison_selected.csv"),
            "scenarios": pd.read_csv(
                data_dir / "cross_game_and_split_summary.csv"
            ),
            "topics": pd.read_csv(data_dir / "topic_summary.csv"),
            "topic_terms": pd.read_csv(data_dir / "topic_term_probabilities.csv"),
            "shap_group": pd.read_csv(data_dir / "shap_group_contributions.csv"),
        }
    return {
        "game_summary": pd.read_csv(PHASE6 / "tables" / "game_summary.csv"),
        "genre_summary": pd.read_csv(PHASE6 / "tables" / "genre_summary.csv"),
        "monthly_game": pd.read_csv(PHASE6 / "tables" / "monthly_by_game.csv"),
        "monthly_overall": pd.read_csv(PHASE6 / "tables" / "monthly_overall.csv"),
        "events": pd.read_csv(PHASE6 / "tables" / "patch_event_windows.csv"),
        "event_by_game": pd.read_csv(PHASE6 / "tables" / "patch_event_by_game.csv"),
        "event_summary": json.loads(
            (PHASE6 / "tables" / "event_summary.json").read_text(encoding="utf-8")
        ),
        "models": pd.read_csv(DELIVERY_DIR / "tables" / "model_comparison_selected.csv"),
        "scenarios": pd.read_csv(
            DELIVERY_DIR / "tables" / "cross_game_and_split_summary.csv"
        ),
        "topics": pd.read_csv(TOPIC / "topic_summary.csv"),
        "topic_terms": pd.read_csv(TOPIC / "topic_term_probabilities.csv"),
        "shap_group": pd.read_csv(PHASE5 / "tables" / "shap_group_contributions.csv"),
    }


def web_figure(name: str, fallback: Path) -> Path:
    candidate = (
        LOCAL_ROOT / name
        if FLAT_DEPLOY
        else WEB_ASSETS / "figures" / name
    )
    return candidate if candidate.exists() else fallback


def image_if_exists(path: Path, caption: str | None = None) -> None:
    if path.exists():
        with Image.open(path) as image:
            image.load()
            pixels = image.width * image.height
            if pixels > 3_500_000:
                scale = math.sqrt(3_500_000 / pixels)
                image = image.resize(
                    (
                        max(1, int(image.width * scale)),
                        max(1, int(image.height * scale)),
                    ),
                    Image.Resampling.LANCZOS,
                )
            st.image(image, caption=caption, width="stretch")
    else:
        st.info(f"图像尚未生成：{path.name}")


def show_dataframe(frame: pd.DataFrame, **kwargs):
    preferred = ["game", "genre_group_zh", "month_utc", "topic_label"]
    first = [column for column in preferred if column in frame.columns]
    rest = [column for column in frame.columns if column not in first]
    st.dataframe(frame[first + rest], hide_index=True, width="stretch", **kwargs)


try:
    bundle = cached_bundle()
    data = load_tables()
except FileNotFoundError as error:
    st.error(f"缺少交付产物：{error}")
    st.code("python phase6_dynamics.py\npython phase7_delivery.py")
    st.stop()


with st.sidebar:
    st.title("Steam 口碑洞察")
    st.caption("文本 + 玩家行为 | 时间外推 | 可解释预测")
    st.markdown(
        """
        **数据范围**  
        2024-12 至 2026-11 UTC  
        12 款游戏，4 个研究类型

        **主模型**  
        融合 XGBoost，锁定验证集阈值
        """
    )
    st.metric("冻结操作点", f"{bundle['threshold']:.2f}")
    st.warning(
        "预测与解释用于课程研究和人工复核，不构成对玩家或游戏的最终裁决。"
    )
    st.caption("总体好评率来自月度公共英文评论计数，不使用 100 条文本样本冒充总体率。")


st.title("Steam 游戏口碑与推荐结果预测")
st.caption(
    "从评论主题、玩家行为、模型泛化到月度口碑与补丁公告窗口的完整分析平台"
)

tabs = st.tabs(
    [
        "游戏口碑总览",
        "关键词与主题",
        "推荐预测",
        "模型性能与 SHAP",
        "月度口碑与补丁",
    ]
)


with tabs[0]:
    st.subheader("游戏口碑总览")
    total_reviews = int(data["monthly_overall"]["total"].sum())
    total_positive = int(data["monthly_overall"]["positive"].sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("公共英文评论", f"{total_reviews:,}")
    c2.metric("总体好评率", f"{total_positive / total_reviews:.2%}")
    c3.metric("游戏数", f"{data['game_summary']['game'].nunique()}")
    c4.metric("月份", f"{data['monthly_overall']['month_utc'].nunique()}")

    selected_game = st.selectbox(
        "选择游戏",
        sorted(data["game_summary"]["game"].unique()),
        key="overview_game",
    )
    game_row = data["game_summary"].loc[
        data["game_summary"]["game"].eq(selected_game)
    ].iloc[0]
    g1, g2, g3, g4 = st.columns(4)
    g1.metric("24 月公共好评率", f"{game_row['public_positive_rate']:.2%}")
    g2.metric("月度波动 SD", f"{game_row['monthly_rate_sd'] * 100:.2f} pp")
    g3.metric("后 12 月减前 12 月", f"{game_row['year_change_pp']:+.2f} pp")
    g4.metric("补丁公告月", f"{int(game_row['patch_note_months'])}")

    game_monthly = data["monthly_game"].loc[
        data["monthly_game"]["game"].eq(selected_game),
        ["month_utc", "positive_rate", "positive_rate_roll3_mean"],
    ].set_index("month_utc")
    game_monthly.columns = ["月度好评率", "3 个月滚动均值"]
    st.line_chart(game_monthly, height=360)

    overview_table = data["game_summary"].copy()
    overview_table["public_positive_rate"] *= 100
    overview_table["year_change_pp"] = overview_table["year_change_pp"]
    show_dataframe(
        overview_table[
            [
                "game",
                "genre_group_zh",
                "public_positive_rate",
                "monthly_rate_sd",
                "year_change_pp",
                "patch_note_months",
            ]
        ].sort_values("public_positive_rate", ascending=False),
    )
    st.caption(
        "总体率按各游戏月全部公共英文评论计数加权；单品游戏率来自该游戏当月的完整评论计数。"
    )


with tabs[1]:
    st.subheader("评论关键词与差评主题")
    st.markdown(
        "LDA 仅在 3,397 条可分析差评上拟合。主题占比描述本样本的投诉构成，不代表 Steam 全体评论。"
    )
    topic_view = data["topics"].copy()
    topic_view["topic_share_pct"] = topic_view["topic_share"] * 100
    show_dataframe(
        topic_view[
            [
                "topic_id",
                "topic_label",
                "topic_size",
                "topic_share_pct",
                "top_10_terms",
            ]
        ],
        column_config={
            "topic_share_pct": st.column_config.ProgressColumn(
                "占比（%）", min_value=0, max_value=20, format="%.2f"
            )
        },
    )

    st.markdown("#### 关键词主题匹配")
    text_for_topics = st.text_area(
        "输入一段英文评论，查看与主题词项的描述性重合",
        value=(
            "The game keeps crashing after the latest update. "
            "Loading screens are too long and the performance is terrible."
        ),
        height=110,
        key="topic_text",
    )
    matches = topic_keyword_matches(bundle, text_for_topics, top_n=5)
    show_dataframe(matches)
    st.caption(
        "这是基于主题 Top 10 词项的关键词重合评分，不是 LDA 后验概率，也不代表文本分类结论。"
    )

    c1, c2 = st.columns(2)
    with c1:
        image_if_exists(
            web_figure(
                "keyword_contrast.png",
                TOPIC / "figures" / "fig02_tfidf_positive_negative_keywords.png",
            ),
            "好评与差评相对关键词",
        )
        image_if_exists(
            web_figure(
                "topic_share_by_game.png",
                TOPIC / "figures" / "fig05_topic_share_by_game.png",
            ),
            "游戏间差评主题构成",
        )
    with c2:
        image_if_exists(
            web_figure(
                "topic_top_terms.png",
                TOPIC / "figures" / "fig03_topic_top_terms.png",
            ),
            "11 个差评主题的 Top 10 词",
        )
        image_if_exists(
            web_figure(
                "topic_monthly_trends.png",
                TOPIC / "figures" / "fig06_topic_monthly_trends.png",
            ),
            "主题随月份变化",
        )


with tabs[2]:
    st.subheader("输入评论和玩家行为，预测是否推荐")
    st.caption(
        "模型已在时间验证集锁定。页面只做推理，不重新训练、不重新选择阈值。"
    )
    with st.form("prediction_form"):
        c1, c2 = st.columns([2, 1])
        with c1:
            review_text = st.text_area(
                "评论正文（英文）",
                value=(
                    "The art direction and combat are excellent, "
                    "but the game keeps crashing after the latest update."
                ),
                height=150,
            )
        with c2:
            game = st.selectbox(
                "游戏",
                sorted(bundle["games"]["game"].unique()),
                key="prediction_game",
            )
            available_months = sorted(
                bundle["monthly"]
                .loc[bundle["monthly"]["game"].eq(game), "month_utc"]
                .unique()
            )
            review_date = st.date_input(
                "评论日期",
                value=pd.Timestamp("2026-11-15").date(),
                min_value=pd.Timestamp("2024-12-01").date(),
                max_value=pd.Timestamp("2026-11-30").date(),
            )
            month_utc = review_date.strftime("%Y-%m")
            if month_utc not in available_months:
                st.error("该月份不在当前分析数据范围内。")
            playtime_hours = st.number_input(
                "评论时游玩小时数",
                min_value=0.0,
                max_value=100_000.0,
                value=55.0,
                step=5.0,
            )

        b1, b2, b3 = st.columns(3)
        steam_purchase = b1.checkbox("通过 Steam 购买", value=True)
        received_for_free = b2.checkbox("免费获得", value=False)
        hardware_known = b3.checkbox("提供硬件信息", value=False)

        if hardware_known:
            h1, h2, h3, h4, h5 = st.columns(5)
            os_family = h1.selectbox(
                "操作系统",
                ["Windows", "Linux", "macOS", "SteamOS", "other"],
            )
            cpu_vendor = h2.selectbox("CPU", ["Intel", "AMD", "other"])
            gpu_vendor = h3.selectbox(
                "GPU", ["NVIDIA", "AMD", "Intel", "Apple", "other"]
            )
            system_ram_gb = h4.number_input(
                "内存（GB）", min_value=1.0, max_value=256.0, value=16.0
            )
            vram_gb = h5.number_input(
                "显存（GB）", min_value=0.5, max_value=64.0, value=8.0
            )
            system_ram_mb = system_ram_gb * 1024.0
            vram_mb = vram_gb * 1024.0
        else:
            os_family = "missing"
            cpu_vendor = "missing"
            gpu_vendor = "missing"
            system_ram_mb = None
            vram_mb = None

        submitted = st.form_submit_button(
            "预测推荐概率", type="primary", width="stretch"
        )

    if submitted:
        result = predict_review(
            bundle,
            review_text=review_text,
            game=game,
            month_utc=month_utc,
            review_date=str(review_date),
            playtime_hours=playtime_hours,
            steam_purchase=steam_purchase,
            received_for_free=received_for_free,
            written_during_early_access=False,
            os_family=os_family,
            cpu_vendor=cpu_vendor,
            gpu_vendor=gpu_vendor,
            system_ram_mb=system_ram_mb,
            vram_mb=vram_mb,
            include_shap=True,
        )
        probability = result["probability_recommend"]
        p1, p2, p3 = st.columns(3)
        p1.metric("推荐概率", f"{probability:.1%}")
        p2.metric("操作点阈值", f"{result['threshold']:.2f}")
        p3.metric("预测结果", "推荐" if result["prediction"] else "不推荐")
        st.progress(min(max(probability, 0.0), 1.0))
        if probability >= result["threshold"]:
            st.success("模型输出高于冻结阈值，判为推荐。")
        else:
            st.warning("模型输出低于冻结阈值，判为不推荐。")

        e1, e2 = st.columns(2)
        with e1:
            st.markdown("#### 本条件的 SHAP 主要贡献")
            shap_frame = result["shap_contributions"].copy()
            shap_frame["shap_value"] = shap_frame["shap_value"].map(
                lambda value: f"{value:+.3f}"
            )
            show_dataframe(shap_frame)
            st.caption(
                "SHAP 单位为 XGBoost 对数几率，正值为推向推荐，负值为推向不推荐。"
            )
        with e2:
            st.markdown("#### 文本与主题诊断")
            diagnostic = result["text_statistics"]
            st.write(
                {
                    "VADER 复合情感": round(diagnostic["sentiment_compound"], 3),
                    "正向情感": round(diagnostic["sentiment_positive"], 3),
                    "负向情感": round(diagnostic["sentiment_negative"], 3),
                    "词数": int(diagnostic["review_word_count"]),
                }
            )
            show_dataframe(result["topic_matches"])
        st.info(
            "概率是模型在 2024-12 至 2026-11 样本与时间外推口径下的估计；"
            "改变模型看到的内容不自动等同于现实世界中改变玩家态度。"
        )


with tabs[3]:
    st.subheader("模型性能和 SHAP 解释")
    st.markdown(
        "测试集对应 2026-09 至 2026-11。模型和阈值只由验证集锁定。"
    )
    show_dataframe(data["models"])
    st.markdown("#### 不同划分下的泛化")
    show_dataframe(data["scenarios"])

    c1, c2 = st.columns(2)
    with c1:
        image_if_exists(
            web_figure(
                "roc_pr_curves.png",
                PHASE3 / "figures" / "fig04_test_roc_pr_curves.png",
            ),
            "测试集 ROC 与差评 PR 曲线",
        )
        image_if_exists(
            web_figure(
                "cross_game_fold_metrics.png",
                PHASE4 / "figures" / "fig02_cross_game_fold_metrics.png",
            ),
            "跨游戏五折指标",
        )
    with c2:
        image_if_exists(
            web_figure(
                "confusion_matrices.png",
                PHASE3 / "figures" / "fig05_test_confusion_matrices.png",
            ),
            "测试集混淆矩阵",
        )
        image_if_exists(
            web_figure(
                "shap_summary.png",
                PHASE5 / "figures" / "fig03_shap_summary.png",
            ),
            "融合 XGBoost 的 SHAP Summary",
        )
    show_dataframe(data["shap_group"])
    image_if_exists(
        web_figure(
            "shap_feature_importance.png",
            PHASE5 / "figures" / "fig04_shap_feature_importance.png",
        ),
        "SHAP 全局特征重要性",
    )
    st.caption(
        "SHAP 与 permutation importance 描述模型依赖，不是统计显著性检验，也不是因果效应。"
    )


with tabs[4]:
    st.subheader("月度口碑与补丁事件")
    summary = data["event_summary"]
    bootstrap = summary["bootstrap"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("完整事件游戏月", summary["complete_event_game_months"])
    c2.metric(
        "游戏等权前后差",
        f"{summary['game_balanced_event_delta_pp']:+.2f} pp",
    )
    c3.metric(
        "无补丁参考差",
        f"{summary['game_balanced_reference_delta_pp']:+.2f} pp",
    )
    c4.metric(
        "聚类 Bootstrap 区间",
        f"[{bootstrap['event_ci_low']:+.2f}, {bootstrap['event_ci_high']:+.2f}]",
    )

    trend_game = st.selectbox(
        "选择游戏查看月度趋势",
        ["全项目"] + sorted(data["monthly_game"]["game"].unique()),
        key="trend_game",
    )
    if trend_game == "全项目":
        trend = data["monthly_overall"][
            ["month_utc", "positive_rate", "positive_rate_roll3_mean"]
        ].set_index("month_utc")
    else:
        trend = data["monthly_game"].loc[
            data["monthly_game"]["game"].eq(trend_game),
            ["month_utc", "positive_rate", "positive_rate_roll3_mean"],
        ].set_index("month_utc")
    trend.columns = ["月度好评率", "3 个月滚动均值"]
    st.line_chart(trend, height=390)

    st.markdown("#### 补丁前后三个月窗口")
    event_view = data["events"].copy()
    event_view = event_view[
        [
            "game",
            "event_month",
            "patchnote_count_in_month",
            "pre3_positive_rate",
            "post3_positive_rate",
            "event_minus_pre_pp",
            "overlaps_another_event_window",
        ]
    ].sort_values("event_minus_pre_pp", ascending=False)
    show_dataframe(event_view)
    show_dataframe(data["event_by_game"])
    st.warning(
        "这是补丁公告前后的描述性窗口对照。公告标签、事件重叠和同期混杂因素使我们不能声称补丁导致了好评率变化。"
    )

    c1, c2 = st.columns(2)
    with c1:
        image_if_exists(
            web_figure(
                "patch_event_windows.png",
                PHASE6 / "figures" / "fig04_patch_event_windows.png",
            ),
            "每个事件的补丁前与补丁后窗口",
        )
    with c2:
        image_if_exists(
            web_figure(
                "patch_event_by_game.png",
                PHASE6 / "figures" / "fig05_patch_event_by_game.png",
            ),
            "各游戏补丁窗口差与无补丁参考",
        )
    image_if_exists(
        web_figure(
            "game_monthly_facets.png",
            PHASE6 / "figures" / "fig02_game_monthly_facets.png",
        ),
        "十二款游戏的总体口碑变化点与补丁公告月",
    )


st.divider()
st.caption(
    "机器学习课程期末项目 | 预测模型、主题分析、跨游戏稳健性、SHAP 与月度事件分析"
)
