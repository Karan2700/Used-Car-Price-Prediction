#!/usr/bin/env python3
"""Build, execute, and export the used-car analysis notebook."""
from __future__ import annotations
import argparse, ast, base64, contextlib, html, io, json, re, sys, traceback, uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
TEMPLATES = [('markdown', '# Used Car Price Explorer\n\n## Vehicle Price Analysis\n\nPredict recorded listing prices, compare model performance, and explore similar vehicles in a 4,345-row used-car sample.\n\nThe source covers seven brands and model years through 2016. Collection date, currency, mileage units, and market are not documented in the CSV. Numerical prices and distances retain their source units. Estimates describe this sample.'), ('markdown', '## 1. Setup\n\nRun the notebook beside `src/` and `data/`. The analysis compares simple median baselines with linear, kernel, and tree-based regression. It evaluates listings whose predictor configurations are absent from training.'), ('code', "from pathlib import Path\nimport sys, json\nimport numpy as np\nimport pandas as pd\nfrom IPython.display import Image\nROOT = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'src/usedcars').is_dir()), None)\nif ROOT is None:\n    raise RuntimeError('Open this notebook from the project folder.')\nsys.path.insert(0, str(ROOT / 'src'))\nfrom usedcars.data import FEATURES, prepare_data\nfrom usedcars.modeling import split_data, find_comparables, validate_car, predict_price\nfrom usedcars.analysis import run_analysis\npd.set_option('display.max_columns', 20)\npd.set_option('display.float_format', lambda value: f'{value:,.2f}')\nprint('Project:', ROOT.name)"), ('markdown', '## 2. Data Source and Quality\n\nThe source fields are Brand, Price, Body, Mileage, EngineV, Engine Type, Registration, Year, and Model. Price is the target; the other eight fields are candidate predictors.\n\nRows without a valid positive price are excluded from supervised evaluation. Exact duplicates with known prices are removed. Engine values outside the documented cleaning rule are set to missing and imputed inside each training fold. High prices and high mileage are retained.\n\nThe pinned source commit and SHA-256 checksum identify the dataset bytes. Source: [used-car CSV](https://github.com/mohamed-reda/used_car_price_prediction_with_linear_regression/blob/master/1.04.%20Real-life%20example.csv).'), ('code', "frame, audit, provenance = prepare_data(ROOT)\ndisplay(pd.Series({k:v for k,v in audit.items() if not isinstance(v, (list,dict))}, name='Data audit').to_frame())\ndisplay(pd.Series(audit['missing_source'], name='Missing source values').to_frame())\nprint('Source SHA-256:', provenance['sha256'])"), ('markdown', '## 3. Development and Test Partitions\n\nListings with identical cleaned predictor values form one configuration group, independent of price. Groups remain together across all splits. This limits leakage from repeated configurations; it does not establish that listings belong to the same physical car.\n\nApproximately 20% of groups are reserved for final testing with seed 27. Development data supplies exploration, feature decisions, and five-fold grouped model selection.'), ('code', "development, test = split_data(frame)\nassert not set(development.group_id) & set(test.group_id)\ndisplay(pd.DataFrame([\n    {'partition':'development','listings':len(development),'configuration_groups':development.group_id.nunique()},\n    {'partition':'test','listings':len(test),'configuration_groups':test.group_id.nunique()},\n]))\ndisplay(development[FEATURES+['price']].head())"), ('markdown', '## 4. Fit and Select Models\n\nThe candidate set includes global, brand, and brand/model medians; linear regression; Ridge; Support Vector Regression; Random Forest; and gradient boosting. Numeric imputation and scaling, categorical encoding, and baseline medians are fitted within each training fold.\n\nVehicle models are encoded together with their brands. A log-mileage feature and a model-field ablation are evaluated. Log-price candidates are transformed back to the recorded price scale for MAE scoring. The direct inverse is not an unbiased conditional-mean correction.\n\nThe configuration with the lowest mean validation MAE is saved before the test set is evaluated. Predictions have the same zero floor in Python and the browser.'), ('code', "results = run_analysis(ROOT)\nARTIFACTS = ROOT / 'artifacts'\ncomparison = pd.read_json(ARTIFACTS / 'validation_results.json')\nselection = json.loads((ARTIFACTS / 'selection.json').read_text())\ndisplay(comparison.drop(columns='fold_mae'))\nprint('Selected configuration:', selection['winner'])"), ('markdown', '## 5. Price Distributions and Brand Differences\n\nThe ordinary and logarithmic views show the price distribution. Brand and body boxplots hide extreme points for readability, while those listings remain in model evaluation. Group differences are unadjusted for the mix of vehicles.'), ('code', "def show_chart(name):\n    display(Image(filename=str(ARTIFACTS / 'figures' / name)))\nshow_chart('01_price_distribution.png')\nshow_chart('02_brand_and_body.png')\ndisplay(development.groupby('brand').agg(listings=('price','size'), median_price=('price','median'), median_year=('year','median')))"), ('markdown', "## 6. Mileage, Year, Engine, and Registration\n\nExamine how recorded prices vary with mileage and manufacturing year, then compare engine and registration fields. These are descriptive associations. The source does not document registration's legal meaning or the mileage scale. Model coverage counts identify sparse categories."), ('code', "show_chart('03_mileage_and_year.png')\nshow_chart('04_engine_and_registration.png')\nshow_chart('05_model_coverage.png')"), ('markdown', '## 7. Validation Performance\n\nMean MAE determines selection. Error bars show the standard deviation across five validation folds. Training errors help identify excessive model flexibility. The final test set remains separate from this comparison.'), ('code', 'show_chart(\'06_model_comparison.png\')\nbaseline = comparison[comparison.model.isin([\'Global median\',\'Brand median\',\'Brand/model median\'])].iloc[0]\nwinner = comparison.iloc[0]\nprint(f"Selected model: {winner[\'model\']}")\nprint(f"Validation MAE: {winner[\'cv_mae\']:,.0f} recorded price units")\nprint(f"Validation MAE reduction versus {baseline[\'model\']}: {1-winner[\'cv_mae\']/baseline[\'cv_mae\']:.1%}")'), ('markdown', '## 8. Final Test Results\n\nAll displayed errors use the original recorded price scale. MAE measures average absolute error; RMSE emphasizes large errors. R² measures explained variation, while the tolerance metrics count predictions within 10% and 20% of recorded prices.\n\nThe test table also includes the best development-selected configuration from each original model family. Subgroup diagnostics use fixed price, year, and mileage bands and identify groups with fewer than 30 listings. Test outcomes are not used for retuning.'), ('code', "test_metrics = pd.read_csv(ARTIFACTS / 'test_metrics.csv')\nsubgroups = pd.read_csv(ARTIFACTS / 'subgroup_metrics.csv')\ndisplay(test_metrics)\ndisplay(subgroups)\nshow_chart('07_test_diagnostics.png')\nprint('Test-only brand/model combinations:', results['test_only_models'])"), ('markdown', "## 9. Feature Importance\n\nPermutation importance is evaluated on a development validation fold with a model fitted only on that fold's training groups. Brand and Model are shuffled together. Correlated inputs can share importance; the results do not establish causal price premiums.\n\nRaw-input Ridge coefficients provide a secondary view. Numeric inputs are standardized, and categorical effects are regularized one-hot contributions."), ('code', "show_chart('08_feature_importance.png')\ndrivers = pd.read_csv(ARTIFACTS / 'feature_importance.csv')\ndisplay(drivers)\ncoefficients = pd.read_csv(ARTIFACTS / 'ridge_coefficients.csv')\ndisplay(coefficients.assign(magnitude=coefficients.coefficient.abs()).sort_values('magnitude', ascending=False).head(15).drop(columns='magnitude'))"), ('markdown', '## 10. Example Estimate and Comparables\n\nThis development listing illustrates the workflow. Independent performance is measured by the test results above. Comparables use brand, model or body, manufacturing year, and mileage. Recorded prices do not influence matching or ranking, and the example itself is excluded.'), ('code', "import joblib\nmodel = joblib.load(ARTIFACTS / 'price_model.joblib')\nexample = development.dropna(subset=['mileage','engine_volume','year']).sort_values('row_id').iloc[0]\ncar = example[FEATURES].to_dict()\nerrors, cautions = validate_car(car, development)\nassert not errors, errors\nestimate = predict_price(model, pd.DataFrame([car]))[0]\nprint(f'Estimated price: {estimate:,.0f} recorded price units')\nprint('Vehicle:', car)\nprint('Support notes:', cautions or 'No basic support warning.')\ncomparables, rule, available = find_comparables(development, car, exclude_id=example.row_id)\nprint('Matching rule:', rule, '| Available:', available)\ndisplay(comparables[FEATURES+['price']])"), ('markdown', "## 11. Findings\n\nThe summary below reports the selected model's measured test performance, baseline improvement, and main validation features. Review it alongside subgroup errors and the source definitions. The dashboard provides point estimates without calibrated prediction intervals."), ('code', 'measured = results[\'test\'][0]\nbaseline = next(row for row in results[\'test\'] if row[\'model\'] == results[\'selected_baseline\'])\nprint(\'Selected model:\', results[\'winner\'])\nprint(f"Test MAE: {measured[\'mae\']:,.0f}; RMSE: {measured[\'rmse\']:,.0f}; R²: {measured[\'r2\']:.3f}")\nprint(f"Within 20% of recorded price: {measured[\'within_20_percent\']:.1%}")\nprint(f"MAE reduction versus {baseline[\'model\']}: {1-measured[\'mae\']/baseline[\'mae\']:.1%}")\nprint(\'Configuration groups shared between development and test:\', results[\'group_overlap\'])\nprint(\'Leading validation features:\', \', \'.join(drivers.head(3).feature))\ndisplay(subgroups[subgroups.dimension==\'price_band\'][[\'segment\',\'n\',\'mae\',\'rmse\',\'within_20_percent\']])'), ('markdown', "## 12. Reproducibility and Scope\n\nThe saved source version, dependencies, split seed, selection record, and model export support reproducibility. Python and browser predictions are checked numerically, and comparable rules are shared across implementations.\n\nThe sample omits condition, service history, location, trim, and accident records. Configuration groups are an imperfect substitute for vehicle IDs. Collection date, currency, market, and mileage units remain undocumented. The analysis does not estimate today's transaction prices.\n\nReferences: [source CSV](https://github.com/mohamed-reda/used_car_price_prediction_with_linear_regression/blob/master/1.04.%20Real-life%20example.csv), [pipelines and transformed targets](https://scikit-learn.org/stable/modules/compose.html), and [Support Vector Regression](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html)."), ('code', "display(pd.Series(results['environment'], name='Execution environment').to_frame())\nprint('Source SHA-256:', results['provenance']['sha256'])\nprint('Build app: python scripts/build_demo.py')")]

def notebook():
    cells=[]
    for kind,source in TEMPLATES:
        cell={'cell_type':kind,'id':uuid.uuid4().hex[:8],'metadata':{},'source':source.strip()+'\n'}
        if kind=='code':cell.update(execution_count=None,outputs=[])
        cells.append(cell)
    return {'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.9'},'project':'Used Car Price Explorer','execution_status':'not_executed'},'nbformat':4,'nbformat_minor':5}

def execute(book, root):
    namespace = {"__name__": "__main__"}
    original = Path.cwd()
    import os
    os.chdir(root)
    try:
        count = 0
        for cell in book["cells"]:
            if cell["cell_type"] != "code":
                continue
            count += 1
            cell["execution_count"] = count
            outputs = cell["outputs"]
            def display(obj):
                data = {}
                png = getattr(obj, "_repr_png_", None)
                if callable(png):
                    value = png()
                    if isinstance(value, tuple): value = value[0]
                    if value: data["image/png"] = base64.b64encode(value).decode() if isinstance(value, bytes) else value
                repr_html = getattr(obj, "_repr_html_", None)
                if callable(repr_html):
                    value = repr_html()
                    if value: data["text/html"] = value
                data["text/plain"] = repr(obj)
                outputs.append({"output_type": "display_data", "metadata": {}, "data": data})
            namespace["display"] = display
            stdout, stderr = io.StringIO(), io.StringIO()
            try:
                with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                    exec(compile(cell["source"], f"UsedCar_Notebook_cell_{count}", "exec"), namespace)
            except Exception as exc:
                outputs.append({"output_type": "error", "ename": type(exc).__name__, "evalue": str(exc), "traceback": traceback.format_exc().splitlines()})
                book["metadata"]["execution_status"] = "failed"
                raise
            finally:
                if stdout.getvalue(): outputs.insert(0, {"output_type": "stream", "name": "stdout", "text": stdout.getvalue()})
                if stderr.getvalue(): outputs.append({"output_type": "stream", "name": "stderr", "text": stderr.getvalue()})
            print(f"Executed notebook cell {count}", flush=True)
        book["metadata"]["execution_status"] = "completed"
        book["metadata"]["language_info"]["version"] = sys.version.split()[0]
    finally:
        os.chdir(original)


def inline(text):
    text = html.escape(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    return re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r'<a href="\2" target="_blank" rel="noopener noreferrer">\1</a>', text)


def markdown_html(text):
    rendered, paragraph = [], []
    def flush():
        if paragraph:
            rendered.append('<p>'+inline(' '.join(paragraph))+'</p>')
            paragraph.clear()
    for line in text.strip().splitlines():
        heading = re.match(r'^(#{1,6})\s+(.+)$', line)
        if heading:
            flush()
            level = len(heading.group(1))
            rendered.append(f'<h{level}>{inline(heading.group(2))}</h{level}>')
        elif not line.strip():
            flush()
        else:
            paragraph.append(line)
    flush()
    return "\n".join(rendered)


def export_html(book, output):
    parts = []
    for cell in book["cells"]:
        if cell["cell_type"] == "markdown":
            parts.append('<section class="narrative">'+markdown_html(cell["source"])+"</section>")
        else:
            parts.append('<section class="execution"><details><summary>Python · cell '+str(cell["execution_count"] or "—")+'</summary><pre><code>'+html.escape(cell["source"])+"</code></pre></details>")
            for item in cell["outputs"]:
                if item["output_type"] == "stream": parts.append('<pre class="output">'+html.escape(item["text"])+"</pre>")
                elif item["output_type"] == "error": parts.append('<pre class="error">'+html.escape(item["evalue"])+"</pre>")
                else:
                    data = item.get("data", {})
                    if "image/png" in data: parts.append('<img alt="Executed analysis figure" src="data:image/png;base64,'+data["image/png"]+'">')
                    elif "text/html" in data: parts.append('<div class="table-wrap">'+data["text/html"]+"</div>")
                    else: parts.append("<pre>"+html.escape(data.get("text/plain", ""))+"</pre>")
            parts.append("</section>")
    status = book["metadata"]["execution_status"]
    banner = "Used Car Price Analysis · Source Listing Sample" if status == "completed" else "Analysis not yet executed"
    css = "body{margin:0;background:#f6f3ea;color:#193d33;font:15px/1.7 Arial,sans-serif}main{max-width:1120px;padding:35px 5vw 70px;margin:auto}header{border-bottom:1px solid #d8d9cd;padding:20px 5vw;font-size:11px;letter-spacing:.14em}h1{font:52px/1.1 Georgia,serif;letter-spacing:-.03em}h2{font:30px/1.25 Georgia,serif;border-top:1px solid #d8d9cd;padding-top:28px;margin-top:45px}p{max-width:850px}.banner{font-size:12px;border-left:3px solid #bf6545;padding:12px 16px;background:#e8e9dc;margin-bottom:25px}a{color:#236952}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px;line-height:1.65;background:#eeeee4;padding:18px;border-radius:4px}.execution{margin:18px 0 30px}.execution details{border:1px solid #d8d9cd;border-radius:4px;padding:9px 13px;font-size:12px}.execution summary{cursor:pointer}.execution img{width:100%;height:auto;display:block;margin:20px 0}.table-wrap{overflow:auto;padding:12px 0}table{border-collapse:collapse;font-size:11px;line-height:1.5;background:#fffdf7;max-width:100%}td,th{padding:9px;border:1px solid #e0e2d7;text-align:left!important}th{color:#193d33;background:#e7eddf}.output{background:#fffdf7;border-left:2px solid #79a18c}.error{color:#9c352e}footer{border-top:1px solid #d8d9cd;margin-top:45px;padding-top:20px;font-size:11px;color:#667268}@media(max-width:700px){h1{font-size:36px}h2{font-size:26px}main{padding-inline:20px}body{font-size:14px}}"
    output.write_text('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Used Car Price Explorer · Analysis</title><style>'+css+'</style></head><body><header>USED CAR PRICE EXPLORER · ANALYSIS</header><main><div class="banner">'+banner+'</div>'+"\n".join(parts)+'<footer>Used Car Price Explorer · Source and methodology documented in the report</footer></main></body></html>')



if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--execute',action='store_true');args=parser.parse_args()
    book=notebook()
    try:
        if args.execute:execute(book,ROOT)
    finally:
        (ROOT/'Used_Car_Price_Analysis.ipynb').write_text(json.dumps(book,indent=1,ensure_ascii=False)+'\n')
        export_html(book,ROOT/'Used_Car_Analysis_Report.html')
    print('Notebook status:',book['metadata']['execution_status'])
