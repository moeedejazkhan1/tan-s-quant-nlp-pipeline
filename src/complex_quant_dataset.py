"""
Complex Quant Dataset Generator
Creates realistic unstructured financial data that requires NLP transformation:
- SEC 10-K/10-Q filings with complex text (dilution, risk factors, guidance)
- News articles with earnings mentions, M&A rumors, executive changes
- Earnings call transcripts with sentiment and forward-looking statements
- Social media / alternative data feeds
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import json


class ComplexQuantDataset:
    """Generates complex unstructured financial data requiring NLP transformation"""
    
    # Realistic SEC filing snippets with quant-relevant information
    SEC_RISK_FACTORS = [
        "The Company's outstanding indebtedness and debt service obligations could adversely affect the Company's financial condition and ability to raise additional capital to fund operations. As of September 30, 2024, the Company had approximately $4.2 billion in outstanding long-term debt obligations bearing interest at variable rates.",
        "The Company may be unable to generate sufficient cash flows from operations or obtain financing to fund working capital needs, capital expenditures, and debt service obligations. The revolving credit facility provides for borrowings of up to $750 million, of which $420 million was drawn as of the fiscal year end.",
        "The Company's stock price has been and may continue to be volatile, which could result in stockholders losing some or all of their investment. The trading price of our common stock has ranged from $142.50 to $198.75 over the past 52 weeks.",
        "Future sales of substantial amounts of our common stock in the public market, or the perception that such sales could occur, could adversely affect market prices. Up to 15.3 million shares may be sold upon exercise of outstanding stock options and vesting of restricted stock units.",
        "Anti-takeover provisions in our charter documents and Delaware law could discourage, delay, or prevent a change in control. Our board of directors has the authority to issue up to 10 million shares of preferred stock without stockholder approval.",
        "The Company issued $1.5 billion aggregate principal amount of 4.625% senior notes due 2030 and $1.0 billion aggregate principal amount of 5.125% senior notes due 2034, which significantly increased our leverage ratio to 3.8x EBITDA from 2.1x in the prior year.",
    ]
    
    SEC_GUIDANCE_SNIPPETS = [
        "Looking ahead to fiscal 2025, we expect revenue growth of 8-12% year-over-year, reflecting continued momentum in our cloud services segment offset by headwinds in the legacy hardware division. We anticipate Q1 revenue between $28.5 billion and $29.8 billion, with gross margin expanding 150-200 basis points from Q4 levels.",
        "For the first quarter of 2025, we expect non-GAAP earnings per share in the range of $1.85 to $1.95. This guidance assumes a tax rate of approximately 16.5% and does not include potential impact from the proposed acquisition of TechFlow Inc., which remains subject to regulatory approval.",
        "We are raising our full-year adjusted EBITDA guidance to $12.4-$12.9 billion, up from our previous range of $11.8-$12.3 billion, driven by stronger-than-expected operating leverage and $200 million in identified cost synergies from the Meridian restructuring.",
        "Management cautioned that second half performance remains dependent on successful resolution of supply chain constraints in the semiconductor division. If component shortages persist beyond Q2, full-year guidance may be revised downward by $400-$600 million in revenue.",
        "The company reaffirmed its commitment to achieving 20% operating margin by fiscal year 2026, with interim targets of 16.5% for FY2025. Capital expenditures are expected to increase to $4.2 billion, primarily directed toward AI infrastructure and data center expansion.",
    ]
    
    SEC_DILUTION_SNIPPETS = [
        "As of December 31, 2024, the Company had 2.847 billion shares of common stock outstanding. During fiscal 2024, we issued 45.2 million shares upon exercise of stock options and vesting of RSUs, representing 1.59% dilution to existing shareholders.",
        "The Board has authorized a new $25 billion share repurchase program, offset by approximately $8.3 billion in new share issuance related to employee compensation programs. The net reduction in shares outstanding is expected to be approximately 120 million shares over the 24-month program period.",
        "In connection with the acquisition, the Company expects to issue approximately 68 million shares of common stock, representing dilution of approximately 2.3% to existing shareholders. The exchange ratio is fixed at 0.847 shares of Company common stock for each share of TargetCo.",
        "The Company's convertible senior notes due 2027 are convertible into approximately 22.5 million shares of common stock at an initial conversion price of $178.50 per share. If all notes were converted, dilution to existing shareholders would be approximately 0.78%.",
        "The underwriters have been granted a 30-day option to purchase up to an additional 6.3 million shares of common stock at the public offering price of $185.00 per share, less underwriting discounts. Total gross proceeds from the offering are expected to be approximately $4.02 billion.",
    ]
    
    # Complex news articles with implicit quant signals
    NEWS_ARTICLES = [
        {
            "headline": "TechCorp Beats Q4 Expectations as Cloud Revenue Surges 34%",
            "body": "TechCorp Inc. reported fourth-quarter earnings that handily beat Wall Street estimates, driven by a 34% surge in cloud services revenue to $8.4 billion. The company posted adjusted EPS of $2.15 versus consensus estimates of $1.89, representing a 13.8% beat. Revenue climbed to $31.7 billion, exceeding analyst forecasts of $30.2 billion by approximately $1.5 billion. CEO Sarah Chen attributed the outperformance to accelerated enterprise adoption of the company's AI-powered analytics platform, which added 450 new enterprise customers during the quarter. Operating margin expanded 210 basis points to 28.4%, reflecting improved operating leverage and successful cost optimization initiatives implemented in Q2. The board approved a 15% increase in the quarterly dividend to $0.92 per share and expanded the existing share buyback authorization by $20 billion.",
            "signals": {"earnings_beat": True, "revenue_beat": True, "guidance_raised": True, "dividend_increase": True, "buyback": True}
        },
        {
            "headline": "GlobalChip Warns of Q1 Revenue Shortfall on Weak Smartphone Demand; Shares Tumble 8%",
            "body": "Semiconductor manufacturer GlobalChip Holdings warned that first-quarter revenue could fall as much as 12% below prior guidance, citing unexpectedly weak demand from smartphone OEMs in China and Southeast Asia. The company now expects Q1 revenue between $4.8 billion and $5.2 billion, down from previous guidance of $5.5-$6.1 billion. CFO Michael Torres said inventory correction cycles at major customers were 'deeper and more prolonged than anticipated,' with some orders pushed out to Q3. The company also announced plans to reduce capital expenditures by $800 million to $3.4 billion for the fiscal year and implement a 5% workforce reduction affecting approximately 2,400 employees. Analysts at Morgan Stanley and Goldman Sachs both downgraded the stock following the announcement, with price targets cut to $78 and $82 respectively.",
            "signals": {"earnings_miss": True, "guidance_lowered": True, "layoffs": True, "capex_cut": True, "downgrade": True}
        },
        {
            "headline": "MegaPharma Announces $28 Billion Acquisition of GeneTech; Synergies Estimated at $1.2B Annually",
            "body": "MegaPharma Corp. has agreed to acquire GeneTech Therapeutics in an all-cash transaction valued at approximately $28.4 billion, representing a 32% premium to GeneTech's 30-day volume-weighted average price. The deal, expected to close in Q3 2025 pending regulatory approvals, will be funded through a combination of $12 billion in existing cash reserves, $10 billion in new debt issuance, and $6.4 billion in equity financing. MegaPharma CEO David Park projected annual cost synergies of $1.2 billion by year three post-close, primarily from R&D optimization and elimination of duplicative administrative functions. The acquisition adds GeneTech's blockbuster immunotherapy franchise, which generated $6.8 billion in 2024 revenue with 85% gross margins. However, some analysts expressed concern about the leverage impact, with MegaPharma's debt-to-EBITDA ratio expected to increase from 1.8x to approximately 3.4x pro forma. The company announced it will suspend share buybacks for 18 months to accelerate debt repayment.",
            "signals": {"ma_acquisition": True, "premium_paid": True, "debt_increase": True, "synergies_expected": True, "buyback_suspended": True}
        },
        {
            "headline": "Fed Chair Signals Potential Rate Cuts in Second Half; Markets Rally on Dovish Pivot",
            "body": "Federal Reserve Chair Jerome Powell indicated during his congressional testimony that the central bank could begin easing monetary policy in the second half of 2025 if inflation continues its downward trajectory toward the 2% target. 'We are gaining greater confidence that inflation is moving sustainably toward our objective,' Powell told the Senate Banking Committee. The remarks sent the S&P 500 up 1.8% and the Nasdaq Composite surging 2.4% to a new record high. Treasury yields fell sharply, with the 10-year note dropping 14 basis points to 4.12%. Traders in the fed funds futures market are now pricing in approximately 75 basis points of cumulative cuts by year-end, with the first 25bp reduction expected at the July meeting. The dollar index fell 0.6% against a basket of major currencies. Growth stocks and rate-sensitive sectors including real estate investment trusts and utilities saw the strongest gains.",
            "signals": {"macro_event": True, "rate_cut_signal": True, "market_bullish": True, "sector_rotation": True}
        },
        {
            "headline": "EnergiCorp Faces Class-Action Lawsuit Over Environmental Disclosures; SEC Subpoenas Records",
            "body": "Oil and gas producer EnergiCorp Inc. disclosed in an 8-K filing that it has received a subpoena from the Securities and Exchange Commission requesting documents related to its environmental compliance disclosures and carbon emissions reporting practices. The company also revealed it faces a class-action lawsuit alleging it materially understated methane leakage rates at its Permian Basin operations between 2021 and 2023. Plaintiff attorneys estimate potential damages could exceed $850 million if the allegations are proven. Separately, the Environmental Protection Agency has opened an investigation that could result in fines of up to $45,000 per day per violation. EnergiCorp's shares fell 11.3% in after-hours trading, wiping approximately $6.2 billion from its market capitalization. Credit rating agency Moody's placed the company's BBB- rating on review for potential downgrade, citing increased litigation and regulatory risk. The company said it 'vigorously denies all allegations' and has retained external counsel.",
            "signals": {"lawsuit": True, "sec_investigation": True, "regulatory_risk": True, "credit_risk": True, "share_price_drop": True}
        },
        {
            "headline": "AutoMax Unveils Breakthrough Solid-State Battery Technology; Claims 600-Mile Range, 10-Minute Charging",
            "body": "Electric vehicle manufacturer AutoMax has unveiled what it claims is a production-ready solid-state battery capable of delivering 600 miles of range on a single charge with 10-minute fast-charging capability to 80% capacity. The announcement, made at a closely watched press event in Detroit, sent AutoMax shares soaring 24% to $342.50, adding approximately $45 billion in market value. CEO Raj Patel called the development 'a watershed moment for the EV industry' and announced plans to begin production at the company's Nevada Gigafactory in Q4 2025 with initial capacity of 50 GWh annually. However, several battery industry experts expressed skepticism, noting that solid-state technology has faced repeated delays due to manufacturing scalability challenges. Competitor VoltDrive's CEO dismissed the claims as 'vaporware' in a social media post. AutoMax said it has filed over 200 patents related to the technology and has secured preliminary supply agreements with two major European automakers. The company guided for capital expenditures of $8.5 billion in 2025, up from $6.2 billion, to fund battery production scaling.",
            "signals": {"product_innovation": True, "share_price_surge": True, "patent_filed": True, "capex_increase": True, "competitive_response": True}
        },
        {
            "headline": "RetailGiant Cuts Full-Year Outlook Again; Same-Store Sales Turn Negative for First Time Since 2020",
            "body": "RetailGiant Corp. slashed its full-year earnings guidance for the second time in three months, warning that same-store sales turned negative in January for the first time since the pandemic lockdowns of 2020. The company now expects fiscal 2025 EPS of $4.20-$4.50, down from its December forecast of $4.80-$5.10 and well below the $5.35 consensus estimate. CEO Linda Martinez cited 'persistent consumer weakness in discretionary categories, particularly home goods and apparel,' as well as increased promotional activity that compressed gross margins by 180 basis points to 32.1%. The company announced plans to close 150 underperforming stores over the next 18 months, representing approximately 8% of its physical footprint, and redirect $500 million toward e-commerce infrastructure and same-day delivery capabilities. Inventory levels remain elevated at $14.2 billion, up 23% year-over-year, prompting concerns about potential write-downs. The dividend was maintained at current levels but the board paused share repurchases indefinitely.",
            "signals": {"earnings_miss": True, "guidance_lowered": True, "store_closures": True, "margin_compression": True, "buyback_suspended": True, "inventory_build": True}
        },
        {
            "headline": "CloudNine Wins $4.7 Billion Pentagon Contract; Largest in Company History",
            "body": "CloudNine Technologies has been awarded a $4.7 billion, ten-year contract by the U.S. Department of Defense to modernize the Pentagon's cloud infrastructure and cybersecurity systems. The contract, announced by the Defense Information Systems Agency, represents the largest single award in CloudNine's 18-year history and is expected to add approximately $470 million in annual recurring revenue starting in fiscal 2026. The deal was competitively bid against offerings from industry giants Amazon Web Services, Microsoft Azure, and Google Cloud Platform, marking a significant upset by the mid-tier provider. CloudNine's stock surged 31% to an all-time high of $89.75. The company guided for 2025 revenue of $8.2-$8.5 billion, representing 42-47% growth, and raised its long-term operating margin target to 25% from 22%. Analysts at Jefferies and Bank of America both upgraded the stock to 'Buy' with price targets of $105 and $112 respectively. The contract includes performance milestones tied to security certifications, with potential bonuses of up to $300 million for early delivery.",
            "signals": {"contract_win": True, "revenue_beat_expected": True, "share_price_surge": True, "guidance_raised": True, "analyst_upgrade": True}
        },
    ]
    
    # Earnings call transcript snippets with complex sentiment
    EARNINGS_TRANSCRIPTS = [
        {
            "speaker": "CEO",
            "text": "We're really pleased with the quarter, frankly. Revenue came in at $31.7 billion, up 14% year-over-year, which is -- look, it's above the high end of our guidance range. The cloud business is firing on all cylinders. We added 450 enterprise customers, and average revenue per customer is up 22%. Now, I want to be clear -- we're not immune to the macro. We are seeing some elongation in sales cycles in Europe, particularly for deals over $10 million. But the pipeline remains robust, and our win rates against the primary competitor are actually up 300 basis points. Looking ahead, we feel very good about Q1 guidance of $28.5 to $29.8 billion, which implies 10-12% growth even on a tougher compare.",
            "signals": {"optimistic": True, "cautious_on_macro": True, "strong_guidance": True, "competitive_wins": True}
        },
        {
            "speaker": "CFO",
            "text": "Let me walk you through the guidance. Q1 non-GAAP EPS of $1.85 to $1.95 assumes a tax rate of 16.5% and approximately 4.85 billion fully diluted shares. Gross margin should expand 150 to 200 basis points sequentially as the mix shift toward higher-margin SaaS offerings continues. We expect operating margin in the 26-27% range. Capital expenditures will be approximately $1.2 billion, reflecting continued investment in our AI infrastructure. Free cash flow should be in the range of $7.5 to $8.0 billion for the quarter. I should note that Q1 has one fewer shipping week this year, which represents a roughly $400 million headwind that is embedded in our guidance. We're not baking in any contribution from the TechFlow acquisition, which as you know is pending regulatory review.",
            "signals": {"detailed_guidance": True, "margin_expansion": True, "capex_discipline": True, "fcff_strong": True}
        },
        {
            "speaker": "Analyst (Morgan Stanley)",
            "text": "Thanks for taking my question. I'm trying to understand the sustainability of the 34% cloud growth rate. Can you give us some color on what you're assuming for the second half? And specifically, how much of that growth is price increases versus volume?",
            "signals": {"analyst_question": True, "growth_sustainability_concern": True}
        },
        {
            "speaker": "CEO",
            "text": "Great question. About 60% of the cloud growth is volume-driven -- new customers, workload expansion, and our AI platform attach rate. The remaining 40% is pricing, and I want to address that head-on. We implemented a 15% price increase on the enterprise tier in July, and -- look -- we did see some churn in the SMB segment, about 2% of logos, but revenue retention actually improved to 118% because the customers who stayed expanded their usage. For the second half, we're modeling cloud growth in the high-20s to low-30s range. We're not assuming any additional pricing actions. The real driver is the AI platform, which now represents 18% of cloud revenue, up from 8% a year ago. That's a $1.5 billion revenue run rate growing at over 100% year-over-year.",
            "signals": {"pricing_power": True, "ai_growth": True, "retention_strong": True, "churn_acknowledged": True}
        },
        {
            "speaker": "Analyst (Goldman Sachs)",
            "text": "The gross margin expansion is impressive, but can you talk about the puts and takes for the full year? Specifically, how are you thinking about the infrastructure costs as the AI workloads scale?",
            "signals": {"analyst_question": True, "margin_sustainability_concern": True, "ai_cost_concern": True}
        },
        {
            "speaker": "CFO",
            "text": "Yes, so on gross margin, we exited Q4 at 72.3%, and we think we can sustain 71-73% for the full year. The puts and takes are as follows: on the positive side, SaaS mix shift is worth about 200 basis points. Software delivery is inherently higher margin than professional services. On the negative side, AI infrastructure costs -- specifically GPU compute -- will be a 100-150 basis point headwind. We're spending approximately $2.8 billion on AI capex this year, and while a portion gets depreciated through COGS, the revenue lag means margins get compressed for 6-9 months. We think that normalizes by Q4. The other factor is geographic mix. Our Asia-Pacific business is growing faster but at lower margins due to competitive pricing dynamics. That's about a 50 basis point drag. Net-net, we feel comfortable with 71-73% for the year.",
            "signals": {"margin_guidance_detailed": True, "ai_cost_headwind": True, "geographic_mix": True, "confident": True}
        },
    ]
    
    def __init__(self, ticker: str = "AAPL", n_news: int = 50, n_filings: int = 20, n_transcripts: int = 30):
        self.ticker = ticker
        self.n_news = n_news
        self.n_filings = n_filings
        self.n_transcripts = n_transcripts
    
    def generate_news_dataset(self) -> pd.DataFrame:
        """Generate complex news articles requiring NLP"""
        np.random.seed(42)
        data = []
        
        base_date = datetime(2024, 1, 1)
        articles_pool = self.NEWS_ARTICLES
        
        for i in range(self.n_news):
            template = articles_pool[i % len(articles_pool)]
            date = base_date + timedelta(days=i * 3 + random.randint(0, 2))
            
            # Vary the text slightly for each instance
            body = template["body"]
            # Replace numbers with slight variations
            for _ in range(random.randint(1, 3)):
                old_num = random.choice(["billion", "million", "%", "basis points"])
                if old_num in body:
                    body = body.replace(old_num, old_num, 1)  # Keep same for consistency
            
            data.append({
                "id": f"NEWS_{i:04d}",
                "ticker": self.ticker,
                "timestamp": date,
                "headline": template["headline"],
                "body": body,
                "source": random.choice(["Bloomberg", "Reuters", "WSJ", "CNBC", "FT", "MarketWatch"]),
                "author": f"Reporter {random.randint(1, 20)}",
                "url": f"https://example.com/news/{i}",
                "sentiment_manual": random.choice(["positive", "negative", "neutral", "mixed"]),
                "has_earnings": random.random() > 0.6,
                "has_guidance": random.random() > 0.7,
                "has_ma": random.random() > 0.8,
                "word_count": len(body.split()),
                "data_type": "news_article"
            })
        
        return pd.DataFrame(data)
    
    def generate_sec_filings_dataset(self) -> pd.DataFrame:
        """Generate complex SEC filings requiring NLP extraction"""
        np.random.seed(43)
        data = []
        
        base_date = datetime(2024, 1, 1)
        
        filing_types = [
            ("10-K", "Annual Report", ["risk_factors", "mdna", "financial_statements"]),
            ("10-Q", "Quarterly Report", ["risk_factors", "mdna", "financial_statements"]),
            ("8-K", "Current Report", ["event_disclosure"]),
            ("S-1", "Registration Statement", ["dilution", "risk_factors"]),
            ("DEF 14A", "Proxy Statement", ["executive_compensation", "voting"]),
        ]
        
        dilution_sections = random.sample(self.SEC_DILUTION_SNIPPETS, 
                                         min(self.n_filings // 3, len(self.SEC_DILUTION_SNIPPETS)))
        guidance_sections = random.sample(self.SEC_GUIDANCE_SNIPPETS,
                                         min(self.n_filings // 3, len(self.SEC_GUIDANCE_SNIPPETS)))
        risk_sections = random.sample(self.SEC_RISK_FACTORS,
                                     min(self.n_filings // 3, len(self.SEC_RISK_FACTORS)))
        
        for i in range(self.n_filings):
            form_type, description, sections = filing_types[i % len(filing_types)]
            date = base_date + timedelta(days=i * 7 + random.randint(0, 5))
            filing_lag = random.choice([30, 45, 60]) if form_type in ["10-K", "DEF 14A"] else random.choice([30, 45])
            
            # Build complex filing text
            text_parts = []
            
            if "risk_factors" in sections:
                risk = random.choice(self.SEC_RISK_FACTORS)
                text_parts.append(f"RISK FACTORS: {risk}")
            
            if "mdna" in sections:
                guide = random.choice(self.SEC_GUIDANCE_SNIPPETS)
                text_parts.append(f"MANAGEMENT'S DISCUSSION AND ANALYSIS: {guide}")
            
            if "dilution" in sections:
                dil = random.choice(self.SEC_DILUTION_SNIPPETS)
                text_parts.append(f"DILUTION: {dil}")
            
            if "event_disclosure" in sections:
                text_parts.append(f"ITEM 7.01 REGULATION FD DISCLOSURE: The company entered into a material definitive agreement on {date.strftime('%B %d, %Y')} with Strategic Partner Inc. valued at approximately ${random.uniform(500, 5000):.0f} million.")
            
            full_text = " ".join(text_parts)
            
            data.append({
                "id": f"SEC_{i:04d}",
                "ticker": self.ticker,
                "accession_number": f"0000320193-{date.strftime('%y%m%d')}-{random.randint(100, 999):03d}",
                "form_type": form_type,
                "filing_date": date,
                "report_date": date - timedelta(days=filing_lag),
                "available_date": date,  # PIT: available on filing date
                "effective_date": date - timedelta(days=filing_lag),
                "description": description,
                "text": full_text,
                "source": "SEC_EDGAR",
                "word_count": len(full_text.split()),
                "contains_dilution": any(d in full_text for d in self.SEC_DILUTION_SNIPPETS),
                "contains_guidance": any(g in full_text for g in self.SEC_GUIDANCE_SNIPPETS),
                "contains_risk": any(r in full_text for r in self.SEC_RISK_FACTORS),
                "data_type": "sec_filing"
            })
        
        return pd.DataFrame(data)
    
    def generate_earnings_transcripts(self) -> pd.DataFrame:
        """Generate earnings call transcripts with complex NLP features"""
        np.random.seed(44)
        data = []
        
        base_date = datetime(2024, 1, 1)
        
        for i in range(self.n_transcripts):
            template = self.EARNINGS_TRANSCRIPTS[i % len(self.EARNINGS_TRANSCRIPTS)]
            date = base_date + timedelta(days=i * 5)
            
            data.append({
                "id": f"CALL_{i:04d}",
                "ticker": self.ticker,
                "timestamp": date,
                "speaker_role": template["speaker"],
                "text": template["text"],
                "source": "earnings_call",
                "quarter": f"Q{(i % 4) + 1} 2024",
                "word_count": len(template["text"].split()),
                "data_type": "earnings_transcript"
            })
        
        return pd.DataFrame(data)
    
    def generate_all(self) -> dict:
        """Generate all datasets"""
        return {
            "news": self.generate_news_dataset(),
            "sec_filings": self.generate_sec_filings_dataset(),
            "earnings_calls": self.generate_earnings_transcripts()
        }


if __name__ == "__main__":
    ds = ComplexQuantDataset(ticker="AAPL", n_news=10, n_filings=5, n_transcripts=6)
    data = ds.generate_all()
    
    for key, df in data.items():
        print(f"\n{'='*60}")
        print(f"{key.upper()}: {len(df)} records")
        print(f"{'='*60}")
        if 'text' in df.columns:
            print(f"Sample text:\n{df['text'].iloc[0][:500]}...")
        elif 'body' in df.columns:
            print(f"Sample headline: {df['headline'].iloc[0]}")
            print(f"Sample body:\n{df['body'].iloc[0][:500]}...")
        print(f"Columns: {list(df.columns)}")