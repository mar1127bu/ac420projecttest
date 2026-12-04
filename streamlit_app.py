# Imports libraries for data processing, financial calculations, visualizations, machine learning, and building the application
import io
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform

# Sets up the page layout, title, and appearance of the application
st.set_page_config(page_title='Portfolio Diversification Stress Tester', page_icon='📊', layout='wide')
st.title('Portfolio Diversification Stress Tester')
st.caption('Explore portfolio concentration, return correlations, volatility, and historical drawdowns. Educational use only.')

# Assumes 252 trading days per year to annualize daily financial calculations
TRADING_DAYS = 252
# Defines historical market downturns that users can select for stress testing
STRESS_WINDOWS = {
    'COVID-19 selloff (Feb–Mar 2020)': ('2020-02-19', '2020-03-23'),
    '2022 bear market (Jan–Oct 2022)': ('2022-01-03', '2022-10-12'),
    'Custom range': None, 
}




# Stores downloaded price data for one hour to avoid repeated API requests
@st.cache_data(ttl=3600, show_spinner=False) 
def download_prices(tickers, start, end): #Downloads historical adjusted stock prices, handles different data formats, and organizes prices by ticker
    raw = yf.download(list(tickers), start=start, end=end, auto_adjust=True, progress=False, threads=False)
    if raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        # Supports current yfinance's price-field-first column arrangement.
        prices = raw['Close'] if 'Close' in raw.columns.get_level_values(0) else raw.xs('Close', axis=1, level=1)
    else:
        prices = raw[['Close']].rename(columns={'Close': tickers[0]})
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=tickers[0])
    return prices.reindex(columns=list(tickers)).apply(pd.to_numeric, errors='coerce')
# Retrieves sector information from Yahoo Finance and stores it for 24 hours to avoid repeated requests
@st.cache_data(ttl=86400, show_spinner=False)
def fetch_sectors(tickers): # Defines a function that retrieves the industry sector of each selected stock
    sectors = {}
    for ticker in tickers:
        try:
            sectors[ticker] = yf.Ticker(ticker).info.get('sector') or 'Unknown'
        except Exception: # Labels the sector as Unknown if the information cannot be retrieved
            sectors[ticker] = 'Unknown'
    return sectors



# Creates a sidebar where users can customize their portfolio and analysis settings
with st.sidebar:
    st.header('Portfolio setup')
    ticker_text = st.text_input('Stock tickers (comma-separated)', 'AAPL, MSFT, JNJ, JPM')
    st.caption('Enter 2 to 12 unique stock tickers, separated by commas.')
    tickers = list(dict.fromkeys(x.strip().upper() for x in ticker_text.split(',') if x.strip()))
    if not 2 <= len(tickers) <= 12: 	# Ensures users enter between 2 and 12 unique stocks
        st.error('Enter 2 to 12 distinct stock tickers.')
        st.stop()
    st.subheader('Portfolio weights (%)')
    st.caption('Select all your stocks before adjusting the weights. Adding or removing stocks will reset the allocation to equal weights.')

    # Calculates an equal starting weight for each stock
    equal_weight = round(100 / len(tickers), 2)

    # Resets all weights when stocks are added or removed
    if st.session_state.get('previous_tickers') != tickers:
        for ticker in tickers:
            st.session_state[f'weight_{ticker}'] = equal_weight

        # Adjusts the last weight to account for rounding
        st.session_state[f'weight_{tickers[-1]}'] = round(
            100 - equal_weight * (len(tickers) - 1), 2
        )
        st.session_state['previous_tickers'] = tickers.copy()

    # Allows users to manually reset their portfolio to equal weights
    if st.button('Reset to equal weights'):
        for ticker in tickers:
            st.session_state[f'weight_{ticker}'] = equal_weight

        st.session_state[f'weight_{tickers[-1]}'] = round(
            100 - equal_weight * (len(tickers) - 1), 2
        )

    # Creates an editable percentage input for each stock
    raw_weights = {}
    for ticker in tickers:
        raw_weights[ticker] = st.number_input(
            f'{ticker} weight (%)',
            min_value=0.0,
            max_value=100.0,
            step=0.01, # Increment change of 0.01 to adjust for stock tickers in the portolio
            format='%.2f',
            key=f'weight_{ticker}'
        )

    # Calculates and displays the total portfolio weight
    total_weight = round(sum(raw_weights.values()), 2)
    st.metric('Total portfolio weight', f'{total_weight:.2f}%')

    # Checks whether the portfolio weights add up to 100%
    if total_weight > 100:
        st.error(f'Reduce your weights by {total_weight - 100:.2f} percentage points.')
        st.stop()

    elif total_weight < 100:
        st.warning(f'You still have {100 - total_weight:.2f}% to allocate.')
        st.stop()

    else:
        st.success('Portfolio weights add up to 100%.')

    # Converts percentages into decimals for financial calculations
    weights = pd.Series(raw_weights, dtype=float) / 100
    
    lookback = st.selectbox('Analysis period', ['2y', '5y', '10y'], index=1) # Allows users to select their historical analysis period and market benchmark for beta
    benchmark = st.text_input('Benchmark for beta', value='SPY').strip().upper()
    st.caption('The benchmark is used to measure how sensitive your portfolio is to market movements. Default: SPY represents the S&P 500.')
    if not benchmark:
        st.error('Enter a benchmark ticker.')
        st.stop()
    st.divider()
    st.subheader('Optional WRDS sector mapping')
    st.caption('Upload a CSV with columns ticker,sector. Do not upload restricted WRDS records to a public repository.')
    sector_file = st.file_uploader('Sector mapping CSV', type=['csv'])



# Establishes the start and end dates based on the user's selected analysis period
end_date = pd.Timestamp.today().normalize() + pd.Timedelta(days=1)
start_date = end_date - pd.DateOffset(years=int(lookback[:-1]))
# Fetch enough history for portfolio analysis and historical stress tests independently.
with st.spinner('Downloading historical prices...'):
    prices = download_prices(tuple(tickers + ([benchmark] if benchmark not in tickers else [])),
                             start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d'))
if prices.empty:      # Stops the analysis if no historical price data is available
    st.error('No price data returned. Check the ticker symbols or retry later.')
    st.stop()

missing = [ticker for ticker in tickers if ticker not in prices or prices[ticker].dropna().empty]
if missing:          # Identifies stocks that do not have available historical price data
    st.error('No data found for: ' + ', '.join(missing))
    st.stop()

# Use only common observed dates: never forward-fill missing historical prices into returns.
asset_prices = prices[tickers].dropna(how='any')
if len(asset_prices) < 65:
    st.error('Not enough overlapping price history. Try different tickers.')
    st.stop()
# Requires at least 65 overlapping price observations for the analysis

# Calculates daily stock returns using the percentage change in historical prices
returns = asset_prices.pct_change().dropna()
w = weights.reindex(tickers).to_numpy()      # Converts portfolio weights into a NumPy array in the same order as the selected stocks
covariance = returns.cov().to_numpy() * TRADING_DAYS     # Calculates the covariance matrix and annualizes it using 252 trading days
portfolio_vol = float(np.sqrt(max(w @ covariance @ w, 0)))      # Calculates annualized portfolio volatility using stock weights and the covariance matrix
portfolio_daily = returns @ w        # Calculates daily portfolio returns using the selected weights, assuming daily rebalancing
portfolio_growth = (1 + portfolio_daily).cumprod()        # Calculates cumulative portfolio growth by compounding daily returns
annual_return = float((portfolio_growth.iloc[-1] ** (TRADING_DAYS / len(portfolio_daily))) - 1) # Calculates annualized portfolio returns and individual stock volatility
stock_vols = pd.Series(np.sqrt(np.diag(covariance)), index=tickers)
if portfolio_vol > 0:     # Measures how much each individual stock contributes to total portfolio volatility
    component_risk = pd.Series(w * (covariance @ w) / portfolio_vol, index=tickers)
    risk_share = component_risk / portfolio_vol
else:
    risk_share = pd.Series(0.0, index=tickers)
drawdown = portfolio_growth / portfolio_growth.cummax() - 1    # Measures how much the portfolio has declined from its previous highest value

# Extracts historical prices for the selected market benchmark
benchmark_prices = prices[benchmark].dropna() if benchmark in prices else pd.Series(dtype=float)
benchmark_returns = benchmark_prices.pct_change().dropna()
common = pd.concat([portfolio_daily.rename('portfolio'), benchmark_returns.rename('benchmark')], axis=1).dropna()
# Calculates how sensitive the portfolio is to movements in the selected market benchmark (SPY is the default).
beta = (common['portfolio'].cov(common['benchmark']) / common['benchmark'].var()) if len(common) > 10 and common['benchmark'].var() > 0 else np.nan

st.caption(f'Analysis uses {asset_prices.index.min():%b %d, %Y} to {asset_prices.index.max():%b %d, %Y} • All returns are historical, not forecasts.')
a,b,c,d = st.columns(4)      # Displays the four main portfolio performance and risk metrics 
a.metric('Annualized volatility', f'{portfolio_vol:.1%}')
b.metric('Annualized historical return', f'{annual_return:.1%}')
c.metric('Maximum drawdown', f'{drawdown.min():.1%}')
d.metric(f'Beta vs {benchmark}', f'{beta:.2f}' if np.isfinite(beta) else 'N/A')



# Organizes the app into six tabs for portfolio analysis and documentation
risk_tab, diversification_tab, stress_tab, data_tab, source_tab, attribution_tab = st.tabs([
    'Risk Overview',
    'Diversification & Sectors',
    'Stress Testing',
    'Data, Definitions, and Instructions',
    'Python Source Code',
    'Code Sources & Attribution'])

# Creates the risk overview section of the application
with risk_tab:
    left, right = st.columns(2)
    with left:
        st.subheader('Portfolio allocation')
        fig = px.pie(values=weights.values, names=weights.index, hole=.45)
        st.plotly_chart(fig, width='stretch') 	# Visualizes portfolio allocation through a donut chart
    with right:
        st.subheader('Contribution to total portfolio risk')
        chart = risk_share.sort_values().rename('Risk contribution').reset_index().rename(columns={'index': 'Ticker'}) # Visualizes how much each stock contributes to overall portfolio risk with a horizontal bar chart
        fig = px.bar(chart, x='Risk contribution', y='Ticker', orientation='h', text='Risk contribution')
        fig.update_traces(texttemplate='%{text:.1%}', textposition='outside')
        fig.update_xaxes(tickformat='.0%')
        st.plotly_chart(fig, width='stretch')
    st.info('Risk contributions sum to 100%. A negative contribution means a holding reduces overall variance in this historical sample.')
    # Identifies the stock contributing the most to overall portfolio risk
    if portfolio_vol > 0:
        highest_risk_stock = risk_share.idxmax()
        highest_risk_share = risk_share[highest_risk_stock]
        highest_risk_weight = weights[highest_risk_stock]

        st.subheader('Portfolio risk insight')
        st.info(
            f'{highest_risk_stock} accounts for '
            f'{highest_risk_weight:.2%} of your portfolio but '
            f'contributes {highest_risk_share:.1%} of its total risk.'
        )
    # Displays a table comparing portfolio weights, individual stock volatility, and contributions to overall risk
    st.subheader('Stock-level risk')
    stats = pd.DataFrame({'Portfolio weight': weights, 'Annualized volatility': stock_vols,
                          'Share of portfolio volatility': risk_share})
    st.dataframe(stats.style.format('{:.2%}'), width='stretch', height=35 * (len(tickers) + 1) + 10)




# Calculates correlations between individual stock returns and displays them in a heatmap to assess diversification
with diversification_tab:
    corr = returns.corr()
    st.subheader('Return correlation heatmap')
    st.plotly_chart(px.imshow(corr, zmin=-1, zmax=1, color_continuous_scale='RdBu_r',
                              text_auto='.2f', aspect='auto'), width='stretch')
    st.subheader('Hierarchical clustering (machine learning)')
    st.caption('Stocks are grouped by similarity in daily return correlations; this is unsupervised clustering, not a prediction.')
    if len(tickers) > 2: 	# Uses unsupervised hierarchical clustering to group stocks with similar historical return patterns
        # Distance sqrt(2(1-rho)); average-linkage agglomerative hierarchical clustering.
        dist = np.sqrt(np.maximum(0, 2 * (1 - corr.to_numpy())))
        np.fill_diagonal(dist, 0)
        tree = linkage(squareform(dist, checks=False), method='average')
        ordered = [tickers[i] for i in leaves_list(tree)]
        st.plotly_chart(px.imshow(corr.loc[ordered, ordered], zmin=-1, zmax=1,
                                  color_continuous_scale='RdBu_r', text_auto='.2f', aspect='auto'),
                        width='stretch')
        st.caption('The reordered matrix places more similarly behaving stocks together.')
    else:
        st.caption('Add a third stock to see a meaningful cluster arrangement.')
    st.subheader('Sector allocation')
    mapping = fetch_sectors(tuple(tickers)) if sector_file is None else {t: 'Unknown' for t in tickers} # Retrieves sector classifications from Yahoo Finance or an uploaded WRDS CSV file
    if sector_file is not None:
        try:
            sector_csv = pd.read_csv(io.BytesIO(sector_file.getvalue()))
            sector_csv.columns = sector_csv.columns.str.strip().str.lower()
            if not {'ticker', 'sector'}.issubset(sector_csv.columns):
                st.warning('CSV needs ticker and sector columns. Unknown sectors will be shown.')
            else:
                mapping.update(dict(zip(sector_csv['ticker'].astype(str).str.upper().str.strip(),
                                        sector_csv['sector'].astype(str))))
        except Exception as exc:
            st.warning(f'Unable to read sector CSV: {exc}') 
    # Groups stocks by sector, calculates total sector weights, and visualizes portfolio concentration across industries
    sector_weights = pd.DataFrame({'sector': [mapping.get(t, 'Unknown') for t in tickers],
                                   'weight': weights.values}).groupby('sector', as_index=False)['weight'].sum()
    st.plotly_chart(px.bar(sector_weights, x='sector', y='weight', text='weight',
                           labels={'sector':'Sector', 'weight':'Portfolio weight'}).update_traces(texttemplate='%{text:.1%}'),
                    width='stretch')
    st.caption('Sector concentration is descriptive; cross-sector correlations also matter.')




# Creates the stress testing section to evaluate portfolio performance during historical market downturns
with stress_tab:
    st.subheader('Historical market downturn simulation') # Allows users to select a historical market downturn or have their own stress testing period
    scenario = st.selectbox('Choose scenario', list(STRESS_WINDOWS))
    # Allows users to enter a hypothetical initial investment amount
    initial_investment = st.number_input(
        'Initial investment ($)',
        min_value=1.0,
        value=10000.0,
        step=100.0,
        format='%.2f'
    )
    if scenario == 'Custom range':
        start_stress = st.date_input('Start date', value=pd.Timestamp('2022-01-03').date())
        end_stress = st.date_input('End date', value=pd.Timestamp('2022-10-12').date())
        stress_start, stress_end = str(start_stress), str(end_stress)
    else:
        stress_start, stress_end = STRESS_WINDOWS[scenario]
    # Retrieves historical prices for the selected scenario and checks whether sufficient data is available
    with st.spinner('Loading stress-window history...'):
        stress_prices = download_prices(tuple(tickers), stress_start,
                                        (pd.Timestamp(stress_end) + pd.Timedelta(days=1)).strftime('%Y-%m-%d'))
    stress_prices = stress_prices.reindex(columns=tickers).dropna(how='any')
    if len(stress_prices) < 3:
        st.warning('This scenario has insufficient overlapping historical prices for the selected stocks. Try a later period or different tickers.')
    else:     # Calculates daily stock and portfolio returns to simulate the growth of an initial $1 investment during the selected scenario
        sr = stress_prices.pct_change().dropna()
        sp = sr @ w
        # Initial level = 1 before first return; constant-weight daily rebalancing.
        performance = pd.concat([pd.Series([1.0], index=[stress_prices.index[0]]), (1+sp).cumprod()])
        # Calculates and displays the total portfolio return and maximum drawdown during the downturn
        performance = performance[~performance.index.duplicated(keep='last')]
        scenario_return = performance.iloc[-1] - 1
        scenario_drawdown = (performance / performance.cummax() - 1).min()
        # Calculates the ending investment value and total dollar gain or loss
        ending_value = initial_investment * performance.iloc[-1]
        dollar_change = ending_value - initial_investment

        # Displays percentage returns and dollar-based performance metrics
        x, y, z, q = st.columns(4)
        x.metric('Return over selected period', f'{scenario_return:.1%}')
        y.metric('Worst drawdown within period', f'{scenario_drawdown:.1%}')
        z.metric('Ending portfolio value', f'${ending_value:,.2f}')
        q.metric('Historical gain / loss', f'${dollar_change:,.2f}')

        # Converts portfolio growth into dollar values based on the initial investment
        portfolio_value = performance * initial_investment

        fig = px.line(
            portfolio_value.rename('Portfolio value').reset_index().rename(columns={'index': 'Date'}),
            x='Date',
            y='Portfolio value',
            title=f'Performance of an initial ${initial_investment:,.2f} investment'
        )
        fig.update_yaxes(tickprefix='$', tickformat=',.0f')
        st.plotly_chart(fig, width='stretch')
        individual = ((1 + sr).prod() - 1).rename('Historical return').sort_values()
        fig = px.bar(
            x=individual.index,
            y=individual.values,
            labels={'x': 'Ticker', 'y': 'Historical return'},
            title='Stock returns during scenario'
        )
        fig.update_yaxes(tickformat='.0%')
        st.plotly_chart(fig, width='stretch')
    st.caption('Simulation assumes daily rebalancing to selected weights, no trading costs, and no taxes. It is a historical scenario, not a forecast.')




# Creates the data, definitions, and instructions section
with data_tab:

    st.header('Data, Methodology, and Definitions')

    # Explains the data sources, financial formulas, machine learning methodology, and limitations
    st.subheader('Data and Methodology')

    st.markdown("""
    **Data:** Yahoo Finance historical adjusted prices via `yfinance`, updated when the 1-hour cache expires. Optional WRDS-derived sector mapping CSV.

    **Portfolio model:** Daily simple returns; annualized covariance = daily covariance × 252; annualized volatility = square root of weighted covariance. Component risk contribution uses each holding’s covariance with the portfolio, weighted and scaled by total volatility.

    **Clustering:** Average-linkage agglomerative hierarchical clustering using correlation distance `sqrt(2 × (1 − correlation))`.

    **Limitations:** Historical relationships can change. Stocks with missing overlapping price history may be excluded from analysis dates; survivorship bias and data-vendor gaps are possible. Do not treat these metrics as investment advice.
    """)

    # Allows users to download historical daily stock returns as a CSV file
    st.download_button(
        'Download analyzed daily returns (CSV)',
        returns.to_csv().encode('utf-8'),
        file_name='portfolio_daily_returns.csv',
        mime='text/csv'
    )

    st.divider()

    # Provides instructions on how to navigate and use the application
    st.header('Instructions and Tips on how to use the app')

    st.subheader('Analysis Statistics Horizontal Ribbon')

    st.markdown("""
    - The top half of the screen contains most of the information pertaining to the inputted portfolio. This information is displayed regardless of the tab selected.
    - Here the user can observe the reference period used for calculations, annualized volatility, annualized historical return, maximum drawdown, and the beta of the portfolio relative to the reference ticker (SPY by default).
    - Beneath these statistics are the different tabs that can be viewed. The user can select the tab to display by clicking on the desired tab.
    """)

    st.subheader('Portfolio Setup Vertical Ribbon')

    st.markdown("""
    - On the left side of the screen there is a vertical ribbon that allows users to input their portfolio parameters. This is the Portfolio Setup (all subsequent instructions within this section refer to items inside this ribbon) and it is always displayed regardless of the tab selected.
    - Inside the box labeled “Stock tickers (comma-separated)” users can input their list of stocks in the portfolio. It is key that the tickers inputted are correct, and the format adheres to what the app expects: 2 to 12 stock tickers, each separated by a comma.
    - In the section labeled “Portfolio weights (%)” users can input the weight of each stock within the portfolio. By default the app assumes equal weight, though users can input whatever weight matches their portfolio. These weights can be adjusted by either pressing the + or - signs next to a stock’s weight in order to adjust by 1bp at a time. Alternatively, the user can type into the weight box their desired weight (note: when manually adjusting weights the user must make sure that all of the weights add up to 100%. If this condition is not met the app will stop working and alert the user of either under or over allocating portfolio weights).
    - In the box labeled “Analysis period” the user can adjust the time frame from which the data used for calculations is retrieved. From the drop down menu the user can select 2y, 5y, and 10y.
    - In the box labeled “Benchmark for beta” the user can input the ticker symbol to serve as a reference point when comparing to the beta of the portfolio (by default, it assumes SPY which has a beta of 1).
    """)

    st.subheader('Risk Overview Tab')

    st.markdown("""
    - Displays graphs and tables representing each stock's weight within the portfolio, and how much they contribute to the portfolio’s overall risk.
    - Users can use this to determine what are the main causes of volatility within the portfolio.
    """)

    st.subheader('Diversification and Sectors Tab')

    st.markdown("""
    - Displays a heatmap of the correlation matrix of the stocks and the hierarchical clustering of the stocks based on daily returns. Additionally, it displays the weight of each sector (technology, healthcare, etc.) within the portfolio.
    - Users can use this to determine avenues for diversifying their portfolio further by comparing how closely related stocks are to one another, and evaluating how other sectors might contribute to the portfolio.
    """)

    st.subheader('Stress Testing')

    st.markdown("""
    - In the “Historical market downturn simulation” section users can select the period for which they want to conduct their stress test.
    - In the box labeled “Choose scenario” users can either choose from the drop down menu the COVID-19 selloff or 2022 bear market as preset options, or alternatively elect to determine a custom range.
    - If the user elects to choose a custom range, 2 additional boxes will appear below, prompting the user to select a start and end date. To select a date the user must press either of the boxes and a calendar will appear. A date will not be selected until the user clicks on a specific day in the calendar.
    - The user can also input their initial investment. It is $10k by default, though it can be adjusted by $100 at a time by pressing the + or - signs next to the box, or alternatively the user can manually type the desired amount.
    - The tab displays the following descriptive statistics: return over selected period, worst drawdown within period, ending portfolio value, and historical gain/loss.
    - The tab also displays a line graph showing the portfolio value over the selected time, and a bar chart showing the breakdown of the return based on each of the constituent stocks.
    - Users can use this to test the resilience of their portfolio to market shocks and observe which stocks within the portfolio are most vulnerable
    """)

    st.divider()

    # Displays the key financial definitions
    st.header('Key Definitions')

    st.markdown("""
    **Diversification:** A portfolio is diversified when it is made up of stocks
    that are not perfectly correlated with one another. Thus, idiosyncratic risk
    of the portfolio is lower than if holding any of the individual constituent
    stocks, since a movement in one could be offset by movements in the other
    stocks in the portfolio.

    **Beta:** The ratio of how sensitive a stock's/portfolio's return is to
    changes in the return of the market at large (mathematically, the covariance
    of the returns of the stock and the market divided by the variance of the
    return of the market).

    **Correlation:** The degree to which the returns of 2 stocks move in unison
    (statistically, the strength of the direction of the linear relationship
    between stock A and stock B).

    **Covariance:** The degree to which the returns of 2 stocks move together,
    given that both have moved away from the average (statistically, the direction
    and magnitude of the relationship between stock A and stock B. Unlike
    correlation, its strength is not standardized, and it is expressed in the
    measurement's original units).

    **Annualized Volatility:** Dispersion of the fluctuations away from the
    average for a stock's/portfolio's return within a year, measured as
    standard deviation per year.

    **Maximum Drawdown:** Observed historical maximum loss on a stock/portfolio
    over a given period from peak to trough.

    **Hierarchical Clustering:** Machine learning technique that groups data
    based on patterns and similarities in tree-like clusters (identified
    patterns lead clusters to merge or split accordingly).

    **Historical Stress Testing:** A type of backtest that evaluates
    stock/portfolio performance during a specified period of time (primarily,
    during times of high volatility and market downturn).
    """)




# Displays the complete Python source code of the application
with source_tab:
    st.subheader('Application Python Source Code')
    st.caption('Complete source code used to run this portfolio diversification application.')

    try:
        with open(__file__, 'r', encoding='utf-8') as source_file:
            source_code = source_file.read()

        st.code(source_code, language='python', line_numbers=True)

    except Exception as exc:
        st.error(f'Unable to display source code: {exc}')


# Displays the coding resources, AI assistance, and sources used to develop the application
with attribution_tab:
    st.header('Code Sources, Libraries & Attribution')

    st.markdown("""
    This application was developed using coding techniques introduced in AC420 lectures, open-source Python libraries, and AI-assisted code generation.
    """)

    st.subheader('1. AI Assistance')

    st.markdown("""
    **LLM Code Generation (OpenAI ChatGPT):** Used to assist with developing, modifying, and debugging the Python code for the following application features:

    - **Application layout:** Creating the multi-tab Streamlit interface, interactive sidebar, user inputs, and financial metric displays.
    - **Portfolio weight system:** Automatically assigning equal weights, retaining customized weights, creating a reset button, and validating portfolio weights.
    - **Data retrieval and preparation:** Downloading historical stock prices, caching data, handling missing values, and validating user inputs.
    - **Portfolio risk analysis:** Implementing financial calculations using Pandas and NumPy and generating dynamic portfolio risk insights.
    - **Hierarchical clustering:** Implementing unsupervised machine learning using SciPy and creating a reordered correlation heatmap.
    - **Sector allocation:** Grouping stocks by sector and calculating their respective portfolio allocations.
    - **Historical stress testing:** Developing historical scenario simulations, customizable investment amounts, and dollar-based performance calculations.
    - **Data visualizations:** Creating interactive donut charts, bar charts, line charts, heatmaps, and financial tables.
    """)

    st.subheader('2. AC420 Lecture Coding Resources')

    st.markdown("""
    - **Lectures 15 and 16 - Equity Valuation:** Applied the techniques of importing Pandas and yfinance, prompting users for stock ticker symbols, and accessing company information through Yahoo Finance. The ticker input was adapted using AI to accommodate multiple stocks.
    - **Lectures 16 and 17 - Comparable Market Ratios:** Adapted the technique of looping through multiple stock tickers, retrieving company-specific information using `yf.Ticker().info`, and implementing `try` and `except` statements for error handling. This technique was applied to retrieve sector classifications rather than valuation information.
    - **Lecture 17 - CAPM and Fama-French Regression:** Applied the Pandas techniques of importing CSV files using `pd.read_csv()` and renaming DataFrame columns using `.rename()`. These techniques were incorporated into the optional sector mapping upload and data preparation for visualizations.
    """)

    st.subheader('3. Open-Source Libraries & Documentation')

    st.markdown("""
    - **Streamlit (`streamlit`):** Used to build the web application, organize tabs, create interactive inputs, manage session state, and display financial metrics and tables. Reference: [Streamlit Documentation](https://docs.streamlit.io/)
    - **NumPy (`numpy`):** Used for numerical calculations, matrix operations, square root calculations, and correlation distance calculations. Reference: [NumPy Documentation](https://numpy.org/doc/)
    - **Pandas (`pandas`):** Used to organize historical stock data, calculate returns, clean missing values, calculate statistical relationships, and group data by sector. Reference: [Pandas Documentation](https://pandas.pydata.org/docs/)
    - **Yahoo Finance (`yfinance`):** Used to retrieve historical adjusted stock prices and company sector classifications. Reference: [yfinance Documentation](https://ranaroussi.github.io/yfinance/)
    - **Plotly (`plotly`):** Used to create interactive portfolio allocation charts, risk contribution charts, correlation heatmaps, and historical performance visualizations. Reference: [Plotly Documentation](https://plotly.com/python/)
    - **SciPy (`scipy`):** Used to implement average-linkage hierarchical clustering through `linkage()`, `leaves_list()`, and `squareform()`. Reference: [SciPy Documentation](https://docs.scipy.org/doc/scipy/reference/cluster.hierarchy.html)
    - **Python I/O (`io`):** Used to process uploaded CSV files through `io.BytesIO()`. Reference: [Python I/O Documentation](https://docs.python.org/3/library/io.html)
    """)

    st.subheader('4. Data Sources')

    st.markdown("""
    - **Yahoo Finance:** Primary source of historical adjusted stock prices and company sector classifications. Reference: [Yahoo Finance](https://finance.yahoo.com/)
    - **Wharton Research Data Services (WRDS):** The application supports optional CSV uploads containing stock ticker and sector classifications. Reference: [WRDS](https://wrds-www.wharton.upenn.edu/)
    """)

