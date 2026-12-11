"""Typeset the four-page Team 15 paper and its bibliography from the result tables."""
import argparse
import csv
from datetime import date
import gzip
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph


INK = colors.HexColor("#202020")
TEAL = colors.HexColor("#14666d")
GRAY = colors.HexColor("#474747")
RULE = colors.HexColor("#808080")
TITLE = "Forecasting Bitcoin Returns and Realized Variance from Intraday Prices and Volume"
LEFT, RIGHT = 55, 557
WIDTH = RIGHT - LEFT


def load_csv(results, name):
    with (results / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def select(rows, **keys):
    return next(row for row in rows if all(row[key] == str(value) for key, value in keys.items()))


class Paper:
    def __init__(self, path):
        self.c = Canvas(str(path), pagesize=letter, pageCompression=1, invariant=1)
        self.c.setTitle(TITLE)
        self.c.setAuthor("Haoming Wang and Minhao Wu, ECE 225A Team 15")
        self.c.setSubject("Quarterly out-of-sample forecasts of BTC/USD returns and realized variance")
        self.y = 0
        self.page = 0

    def start(self):
        self.page += 1
        self.y = 745 if self.page == 1 else 731
        if self.page > 1:
            self.c.setFont("Times-Italic", 9)
            self.c.setFillColor(GRAY)
            self.c.drawString(LEFT, 755, "Wang and Wu")
            self.c.drawRightString(RIGHT, 755, "Forecasting Bitcoin Returns and Realized Variance")

    def p(self, text, size=11.5, leading=14.5, gap=6, font="Times-Roman", color=INK,
          align=TA_JUSTIFY, inset=0):
        style = ParagraphStyle("p", fontName=font, fontSize=size, leading=leading, textColor=color,
                               alignment=align, leftIndent=inset, rightIndent=inset)
        para = Paragraph(text, style)
        _, height = para.wrap(WIDTH, 1000)
        self.y -= height
        para.drawOn(self.c, LEFT, self.y)
        self.y -= gap

    def title(self, text):
        self.p(text, 14, 17, 7, "Times-Bold", align=TA_LEFT)

    def h(self, text):
        self.y -= 3
        self.p(text, 12, 15, 4, "Times-BoldItalic", align=TA_LEFT)

    def caption(self, text):
        self.p(text, 10, 12, 7, "Times-Roman", GRAY, align=TA_LEFT)

    def table_title(self, number, title):
        self.p(f"<b>Table {number}.</b> {title}", 10.5, 13, 3, align=TA_LEFT)

    def table(self, headers, rows, widths):
        assert sum(widths) == WIDTH
        row_h = 19
        self.c.setStrokeColor(INK)
        self.c.setLineWidth(.8)
        self.c.line(LEFT, self.y, RIGHT, self.y)
        for n, row in enumerate([headers, *rows]):
            x = LEFT
            self.c.setFillColor(INK)
            self.c.setFont("Times-Bold" if n == 0 else "Times-Roman", 10.5)
            for index, (val, width) in enumerate(zip(row, widths)):
                if index == 0:
                    self.c.drawString(x+6, self.y-13, str(val))
                else:
                    self.c.drawRightString(x+width-6, self.y-13, str(val))
                x += width
            self.y -= row_h
            if n in (0, len(rows)):
                self.c.setLineWidth(.8 if n == len(rows) else .4)
                self.c.line(LEFT, self.y, RIGHT, self.y)
        self.y -= 6

    def figure(self, path, height):
        self.c.drawImage(ImageReader(str(path)), LEFT, self.y-height, width=WIDTH, height=height,
                         preserveAspectRatio=True, anchor="c", mask="auto")
        self.y -= height + 4

    def finish(self):
        if self.y < 36:
            raise ValueError(f"Page {self.page}: text exceeded writing area ({self.y:.1f})")
        self.c.setFillColor(GRAY)
        self.c.setFont("Times-Roman", 10)
        self.c.drawCentredString(306, 26, str(self.page))
        print(f"Page {self.page}: content ends at {self.y:.0f} pt")
        self.c.showPage()


def data_page(p, results):
    audit = json.loads((results / "audit_summary.json").read_text())
    diagnostics = json.loads((results / "training_diagnostics.json").read_text())
    p.start()
    p.p(TITLE, 21, 24, 9, "Times-Bold", align=TA_CENTER)
    p.p("Haoming Wang and Minhao Wu", 13, 16, 2, align=TA_CENTER)
    p.p("University of California San Diego · ECE 225A, Team 15 · December 2026",
        10.5, 13, 12, align=TA_CENTER)
    p.p("<b>Abstract.</b> We compare forecasts of BTC/USD returns at one minute, one hour and one day with forecasts of next-day realized variance. Models are refitted quarterly on an expanding sample of minute bars from 2017 to 2022. None of six return comparisons shows a statistically reliable improvement over a zero-return forecast. Across 689 forecast days, a heterogeneous autoregressive model reduces mean squared error by 28.0% relative to a 30-day variance average. Improvements are statistically significant under QLIKE loss. An hourly return strategy underperforms buy-and-hold before costs and breaks even against cash at 1.79 basis points per side.", 10.8, 13.7, 5, inset=16)
    p.p("<i>Keywords:</i> Bitcoin, return predictability, realized variance, transaction costs.", 10.6, 13, 11, inset=16)
    p.title("1. Introduction")
    p.p("Yesterday's price is often close to today's, even when the next return is difficult to predict. The distinction matters for two decisions: trading on the direction of a price change and estimating exposure to a large move. We ask how much past returns and trading volume improve forecasts of each quantity, and whether any gain in return accuracy translates into trading profits. We compare models with simple benchmarks at identical forecast origins and examine the incremental contribution of volume.")
    p.title("2. Data and Methods")
    p.h("2.1  Market data and quality checks")
    p.p(f"The Kaggle Bitcoin Historical Dataset [1] contains five minute-bar files with {audit['rows']:,} BTC/USD observations. The records run from 1 January 2017 at 00:01 to 1 March 2022 at 03:43 UTC. We sorted the bars, matched date strings to Unix timestamps and checked price and volume fields. Every timestamp was unique and every open, high, low and close passed the positivity and range checks.")
    p.p(f"The minute grid has {audit['missing_minutes']:,} missing bars across seven gaps, including 39,316 in one interruption spanning 23 November to 20 December 2020. We leave gaps empty. Of {audit['unchanged_close_transitions']:,} consecutive one-minute transitions with unchanged closes, {audit['unchanged_transitions_with_positive_volume']:,} had positive volume at the ending bar. The longest constant-close run lasted {audit['longest_equal_close_run_elapsed_minutes']} minutes. We retain valid flat prices and extreme returns. For simulated fills we require recorded trading volume.")
    p.h("2.2  Training-period dependence")
    p.p(f"In 2017-2019, the 1st and 99th percentiles of minute log returns were {100*diagnostics['q01']:.3f}% and +{100*diagnostics['q99']:.3f}%. Excess kurtosis was {diagnostics['excess_kurtosis']:.1f}. Lag-one autocorrelation was {diagnostics['acf1_return']:.3f} for signed returns and +{diagnostics['acf1_abs_return']:.3f} for absolute returns. Large moves therefore tended to follow large moves. The variance of an h-minute return divided by h times the one-minute variance was {diagnostics['vr_60']:.2f} at one hour and {diagnostics['vr_1440']:.2f} at one day. The out-of-sample tests below examine whether either historical pattern supports a forecast.")
    p.h("2.3  Out-of-sample design")
    p.p("At each quarter boundary from January 2020, we refit on the expanding past and predict the next quarter [2]. Return models use only training labels that resolved before refitting. Scaling uses the same training set. The competing forecasts within each comparison share origins and targets. We evaluate variance with complete UTC days and separately simulate what an hourly signal could have traded.")
    p.finish()


def returns_page(p, results):
    scores = load_csv(results, "returns_metrics.csv")
    boots = load_csv(results, "returns_bootstrap.csv")
    ablation = load_csv(results, "returns_ablation.csv")
    horizons = [(1,"One minute"), (60,"One hour"), (1440,"One day")]
    p.start()
    p.title("3. Return Forecasts")
    p.h("3.1  Model specification")
    p.p("A forecast made at time t targets log(P<sub>t+h</sub>/P<sub>t</sub>), with h equal to 1, 60 or 1,440 minutes. We use a fixed UTC grid so adjacent targets at each horizon do not overlap. A candle's close and volume become available at its right edge. Scoring requires a full feature window and a continuous path of observed minute returns through the target.")

    p.p("Zero predicts no change. The historical mean uses the average eligible training return at the same horizon. Ridge regression uses standardized inputs and penalty 10. Both Ridge and a boosted-tree model use past 1-, 5-, 60- and 1,440-minute returns, square roots of 60- and 1,440-minute realized variance, and two BTC-volume contrasts. The contrasts compare current volume with its hourly mean and the hourly mean with the daily mean on a log(1 + volume) scale. Boosting fits 50 trees, up to seven leaves each, at learning rate 0.07, using at most 100,000 training observations per refit.")
    p.h("3.2  Forecast accuracy and inference")
    p.p("Ridge improves on zero at the hourly and daily horizons. The tree model achieves its only positive score at the minute horizon (Table 1).")
    p.table_title(1, "Out-of-sample return forecasts relative to the zero-return benchmark.")
    rows = []
    for h, name in horizons:
        def sc(model):
            return select(scores, horizon_min=h, period="all", model=model)
        precision = 4 if h == 1 else 3
        rows.append([name, f"{int(sc('zero')['n']):,}", f"{100*float(sc('zero')['rmse']):.3f}%",
                     f"{100*float(sc('historical')['r2_vs_zero']):.{precision}f}",
                     f"{100*float(sc('ridge')['r2_vs_zero']):.3f}",
                     f"{100*float(sc('boost')['r2_vs_zero']):.3f}"])
    p.table(["Horizon","Forecasts","Zero RMSE","Mean","Ridge","Boost"], rows, [104,85,89,71,76,77])
    p.caption("The final three columns show out-of-sample R-squared in percent, computed as 100 × (1 - model squared-error sum / zero squared-error sum). Positive values mean lower squared error.")

    p.p("We sum each model's squared errors within each day, resample paired blocks of consecutive days inside uninterrupted calendar runs, then recompute the ratio of total losses. This keeps the original per-forecast weighting. Seven-day blocks and 1,999 draws give the marginal 95% percentile intervals below. Holm adjustment [3] covers six one-sided tests, two learned models at three horizons.")
    rows = []
    for h,name in horizons:
        d = select(boots, horizon_min=h, model="ridge", block_days=7)
        vals=[100*float(select(scores, horizon_min=h, period=year, model="ridge")["r2_vs_zero"])
              for year in [2020,2021,2022]]
        rows.append([name, f"[{100*float(d['lo']):.2f}, {100*float(d['hi']):.2f}]",
                     *[f"{v:+.2f}" for v in vals]])
    p.table_title(2, "Ridge forecast performance by horizon and calendar year. The 2022 sample ends on March 1.")
    p.table(["Ridge R-squared (%)","Overall 95% interval","2020","2021","2022 to Mar 1"], rows,
            [127,132,72,70,101])
    p.p("The intervals for Ridge in Table 2 and the three corresponding intervals for boosting all include zero. The smallest adjusted p-value is 0.765 with 7-day blocks and 0.666 with 14-day blocks. The hourly and daily Ridge gains are concentrated in 2020.")
    diff=[100*float(select(ablation, horizon_min=h,period="all")["change_in_r2"]) for h,_ in horizons]
    p.p(f"Removing the two volume inputs and refitting Ridge isolates their incremental contribution on identical cases. Adding volume changes R-squared by {diff[0]:+.3f}, {diff[1]:+.3f} and {diff[2]:+.3f} percentage points for minute, hourly and daily returns. Only the hourly change is positive in this descriptive comparison.")
    p.finish()


def variance_page(p, results):
    scores = load_csv(results, "vol_scores.csv")
    p.start()
    p.title("4. Realized Variance Forecasts")
    p.h("4.1  Target and competing models")
    p.p("Daily realized variance (RV) sums 1,440 squared minute log returns. Of 1,852 complete days, 1,691 have 30 consecutive prior RVs. All four models score the same 689 days from February 2020 through February 2022 (296, 334 and 59 in the three calendar years).")
    p.p("Yesterday's RV and the 30-day mean are persistence benchmarks. The heterogeneous autoregressive (HAR) regression [4] uses yesterday's RV and trailing 7- and 30-day means. GARCH(1,1) [5] uses yesterday's squared return and fitted variance. We estimate the model by Gaussian quasi-maximum likelihood with zero conditional mean, reset variance at gaps to its long-run level, and convert forecasts to squared decimal-return units.")
    p.h("4.2  Forecast losses and robustness")
    p.table_title(3, "Daily realized variance losses on the 689 common forecast days.")
    rows=[]
    for m,name in [("rolling30","Past 30 days"),("yesterday","Yesterday"),("har","HAR (1/7/30)"),("garch","GARCH(1,1)")]:
        r=select(scores,model=m,period="all")
        rows.append([name, f"{float(r['mse'])*1e5:.3f}", f"{float(r['mse_gain_vs_rolling30'])*100:.1f}%",
                     f"{float(r['qlike']):.4f}"])
    p.table(["Forecast","MSE (×100,000)","MSE gain vs 30 days","QLIKE"],rows,[137,118,161,86])
    p.caption("For observed variance <i>v</i> and forecast <i>f</i>, QLIKE = v/f - log(v/f) - 1 [6]. Both losses reward smaller errors. MSE gives large absolute misses on volatile days more influence.")
    p.figure(results/"volatility.png", 129)
    p.caption("Figure 1. The HAR forecast tracks clusters of high variance and misses abrupt spikes. Line breaks mark days excluded by the completeness rules. The vertical scale is logarithmic.")
    p.p("GARCH minimizes MSE and HAR minimizes QLIKE (Table 3). With 5,000 paired 7-day block draws, the mean QLIKE gain over the 30-day benchmark is 0.124 for HAR (95% interval 0.030 to 0.191) and 0.109 for GARCH (0.020 to 0.173). Holm-adjusted two-sided p-values are 0.035 for both across two models and two losses. With 14-day blocks both are 0.037. MSE gains for both models have intervals spanning zero. Yesterday's RV beats HAR on QLIKE in 2020 (0.240 vs 0.283).")
    sensitivity = select(load_csv(results, "sampling_sensitivity.csv"), minutes=5, model="har")
    p.p(f"Using five-minute returns to rebuild both the target and its history, HAR still cuts MSE by {100*float(sensitivity['reduction_vs_lag30']):.1f}% relative to its own 30-day benchmark on the same 689 dates.")
    vrows = load_csv(results, "vol_volume.csv")
    raw = select(vrows, model="har_volume", period="all")
    log_plain = select(vrows, model="log_har", period="all")
    log_vol = select(vrows, model="log_har_volume", period="all")
    p.p(f"Adding yesterday's log BTC volume relative to its 30-day mean to HAR raised MSE by {-100*float(raw['mse_gain_within_family']):.2f}%. Nine negative forecasts needed a positive floor, inflating QLIKE. In a post-hoc log-HAR check that guarantees positive forecasts, volume changed QLIKE from {float(log_plain['qlike']):.4f} to {float(log_vol['qlike']):.4f} and raised MSE by {-100*float(log_vol['mse_gain_within_family']):.2f}%. Volume added little under either specification.")
    p.finish()


def draw_wealth(p, path):
    # Last available mark per UTC week; keep the original start and liquidation.
    with gzip.open(path, "rt", newline="") as handle:
        rows = csv.DictReader(handle)
        points = {}
        first = None
        for row in rows:
            day = date.fromisoformat(row["utc"][:10])
            point = (day, float(row["ridge_1bp_wealth"]), float(row["buy_hold_1bp_wealth"]))
            if first is None:
                first = point
            points[day.isocalendar()[:2]] = point
    series = [first, *points.values()]
    x0, x1 = LEFT + 29, RIGHT - 8
    top, bottom = p.y - 4, p.y - 54
    bound = max(max(r[1:]) for r in series)
    ymax = int(bound // 2 + 1) * 2
    def x(day):
        return x0 + (x1 - x0)*(day-series[0][0]).days/(series[-1][0]-series[0][0]).days
    def y(value):
        return bottom + (top-bottom)*value/ymax
    p.c.setFont("Helvetica", 8)
    for tick in [0, ymax//2, ymax]:
        p.c.setStrokeColor(RULE)
        p.c.setLineWidth(.35)
        p.c.line(x0, y(tick), x1, y(tick))
        p.c.setFillColor(GRAY)
        p.c.drawRightString(x0-5, y(tick)-2, f"${tick}")
    for i, color in [(2, colors.HexColor("#757788")), (1, TEAL)]:
        pen = p.c.beginPath()
        for j, row in enumerate(series):
            if j == 0 or (row[0]-series[j-1][0]).days > 14:
                pen.moveTo(x(row[0]), y(row[i]))
            else:
                pen.lineTo(x(row[0]), y(row[i]))
        p.c.setStrokeColor(color)
        p.c.setLineWidth(1.25 if i == 1 else 1)
        p.c.drawPath(pen)
    p.c.setFillColor(GRAY)
    for day, label in [(date(2020,1,1), "Jan 2020"),(date(2021,1,1),"Jan 2021"),(date(2022,1,1),"Jan 2022")]:
        p.c.drawString(x(day), bottom-9, label)
    p.y = bottom - 14


def trading_page(p, results):
    costs=load_csv(results,"cost_summary.csv")
    p.start()
    p.title("5. Economic Evaluation")
    p.p("The hourly rule holds Bitcoin on positive Ridge signals and cash otherwise. The 09:59 UTC bar is available at 10:00. We execute at the first positive-volume minute open from 10:01, with a one-hour expiry. Missing signals and expired orders preserve the previous position through gaps.")
    p.table_title(4, "Cumulative net returns under four one-way transaction costs.")
    rows=[]
    for m,name in [("ridge","Hourly Ridge"),("buy_hold","Buy and hold BTC"),("cash","Cash (zero interest)")]:
        vals=[100*float(select(costs,strategy=m,period="all",cost_oneway_bps=b)["net_total_return"]) for b in [0,1,5,10]]
        rows.append([name,*[f"{v:+.2f}%" if v else "0.00%" for v in vals]])
    p.table(["Strategy","0 bp","1 bp","5 bp","10 bp"],rows,[145,89,89,89,90])
    p.caption("1 January 2020 to 1 March 2022, 00:01 UTC at both endpoints. A basis point (bp) equals 0.01%. Each strategy starts with one dollar and liquidates at the end. Returns include compounding.")
    p.p("Of 18,960 scheduled decisions, 18,233 generated signals within the trading window. Five expired. The remaining 18,228 instructions changed holdings only when the target switched. Ridge bought 4,483 times and sold 4,483 times. Buy-and-hold traded twice.")
    p.p("At a fractional one-way cost c, buying costs P(1+c) per coin and selling yields P(1-c). Each completed round trip thus multiplies gross wealth by (1-c)/(1+c). Setting 4.9807 × [(1-c)/(1+c)]<super>4483</super> = 1 gives a break-even cost against cash of 1.79 bp per side. At 1 bp the strategy gained 297.18% in 2020, lost 49.85% in 2021 and gained 2.02% in the final partial year (Figure 2).")
    draw_wealth(p, results/"cost_paths.csv.gz")
    p.caption("Figure 2. Value of one dollar at 1 bp per side. Teal is hourly Ridge and gray is buy-and-hold. Weekly marks show the changing relative performance. The gap marks missing data.")
    p.title("6. Discussion and Limitations")
    p.p("Volatility clusters create a useful signal for risk estimation even when the sign of the next return remains uncertain. Small improvements in squared return error can also coexist with substantial turnover (Table 4). Generalization is limited by the single BTC/USD series, the extended outage, and prior exploratory inspection of volatility in the evaluation period. Minute-bar opens proxy fills. The data do not identify bid-ask spreads, available depth or market impact.")
    p.title("7. Conclusion")
    p.p("Historical prices supported next-day variance forecasts in this sample. The evidence for return predictability was weak, the contribution of volume was small across specifications, and the trading rule failed to outperform buy-and-hold. Testing these findings on another venue and a later period would address their external validity.")
    p.h("Author Contributions and AI Disclosure")
    p.p("Team 15 specified the research question, horizons and benchmarks in its submitted plan. OpenAI Codex implemented and ran the analyses, checked the results, generated the tables and figures, and drafted and formatted the manuscript.",size=11.1,leading=14.7)
    p.finish()


def references(p):
    p.start()
    p.title("References")
    items = [
        ("Kottarathil, P. <i>Bitcoin Historical Dataset</i>. Kaggle. BTC/USD minute OHLC and volume files, 2017-2022.", "https://www.kaggle.com/datasets/prasoonkottarathil/btcinusd", "Kaggle dataset"),
        ("Hyndman, R. J., and G. Athanasopoulos (2021). <i>Forecasting: Principles and Practice</i>, 3rd ed., section 5.10, Time series cross-validation. OTexts.", "https://otexts.com/fpp3/tscv.html", "Open textbook"),
        ("Holm, S. (1979). A Simple Sequentially Rejective Multiple Test Procedure. <i>Scandinavian Journal of Statistics</i> 6(2), 65-70.", "https://www.jstor.org/stable/4615733", "Original article"),
        ("Corsi, F. (2009). A Simple Approximate Long-Memory Model of Realized Volatility. <i>Journal of Financial Econometrics</i> 7(2), 174-196.", "https://doi.org/10.1093/jjfinec/nbp001", "doi:10.1093/jjfinec/nbp001"),
        ("Bollerslev, T. (1986). Generalized Autoregressive Conditional Heteroskedasticity. <i>Journal of Econometrics</i> 31(3), 307-327.", "https://doi.org/10.1016/0304-4076(86)90063-1", "doi:10.1016/0304-4076(86)90063-1"),
        ("Patton, A. J. (2011). Volatility Forecast Comparison Using Imperfect Volatility Proxies. <i>Journal of Econometrics</i> 160(1), 246-256.", "https://doi.org/10.1016/j.jeconom.2010.03.034", "doi:10.1016/j.jeconom.2010.03.034"),
    ]
    for i,(reference,url,label) in enumerate(items,1):
        p.p(f"<b>[{i}]</b> &nbsp; {reference}<br/><link href='{url}' color='#14666d'><u>{label}</u></link>", gap=14)
    p.finish()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("Team15_Report.pdf"))
    args=parser.parse_args()
    p=Paper(args.output)
    data_page(p,args.results)
    returns_page(p,args.results)
    variance_page(p,args.results)
    trading_page(p,args.results)
    references(p)
    p.c.save()


if __name__ == "__main__":
    main()
