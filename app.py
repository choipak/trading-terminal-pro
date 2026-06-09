# -*- coding: utf-8 -*-
import streamlit as st
import requests
import pandas as pd
from datetime import datetime
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time

st.set_page_config(
    page_title="TradingTerminal Pro",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.stApp{background-color:#131722;color:#D1D4DC}
section[data-testid="stSidebar"]{background-color:#1E2130}
.signal-box{padding:10px;border-radius:8px;text-align:center;margin:4px 0}
.long-signal{background:rgba(38,166,154,0.2);border:1px solid #26A69A;color:#26A69A}
.short-signal{background:rgba(239,83,80,0.2);border:1px solid #EF5350;color:#EF5350}
.neutral-signal{background:rgba(245,203,75,0.2);border:1px solid #F5CB4B;color:#F5CB4B}
.info-card{background:#1E2130;padding:10px;border-radius:6px;margin:3px 0}
h1,h2,h3{color:#D1D4DC!important}
.stButton>button{background:#2196F3;color:white;border:none;border-radius:6px;width:100%}
</style>
""", unsafe_allow_html=True)

SYMBOLS=["BTCUSDT","ETHUSDT","XRPUSDT","SOLUSDT","BNBUSDT","DOGEUSDT",
         "ADAUSDT","SUIUSDT","LINKUSDT","AVAXUSDT","HYPEUSDT","ARBUSDT",
         "DOTUSDT","MATICUSDT","UNIUSDT"]
INTERVALS={"1M":"1m","3M":"3m","5M":"5m","15M":"15m","30M":"30m",
           "1H":"1h","4H":"4h","12H":"12h","1D":"1d","1W":"1w"}
RANGES={"7일":50,"14일":100,"30일":200,"전체":300}

@st.cache_data(ttl=15)
def get_klines(symbol,interval,limit=200):
    r=requests.get("https://api.binance.com/api/v3/klines",
        params={"symbol":symbol,"interval":interval,"limit":limit},timeout=15)
    d=r.json()
    if not isinstance(d,list): raise Exception(str(d))
    return ([datetime.fromtimestamp(x[0]/1000) for x in d],
            [float(x[1]) for x in d],[float(x[2]) for x in d],
            [float(x[3]) for x in d],[float(x[4]) for x in d],
            [float(x[5]) for x in d])

def calc_ema(prices,n):
    return pd.Series(prices).ewm(span=n,adjust=False).mean()

def calc_rsi(prices,p=14):
    s=pd.Series(prices);d=s.diff()
    g=d.where(d>0,0).rolling(p).mean();l=(-d.where(d<0,0)).rolling(p).mean()
    return (100-(100/(1+g/l))).fillna(50)

def calc_macd(prices,fast=12,slow=26,signal=9):
    s=pd.Series(prices)
    ef=s.ewm(span=fast,adjust=False).mean();es=s.ewm(span=slow,adjust=False).mean()
    m=ef-es;sg=m.ewm(span=signal,adjust=False).mean()
    return m,sg,m-sg

def calc_bb(prices,n=20,k=2):
    s=pd.Series(prices);mid=s.rolling(n).mean();std=s.rolling(n).std()
    return mid+k*std,mid,mid-k*std

def calc_adx(highs,lows,closes,p=14):
    h=pd.Series(highs);l=pd.Series(lows);c=pd.Series(closes)
    tr=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    atr=tr.rolling(p).mean()
    dmp=(h-h.shift()).where((h-h.shift())>(l.shift()-l),0).clip(lower=0)
    dmm=(l.shift()-l).where((l.shift()-l)>(h-h.shift()),0).clip(lower=0)
    dip=100*dmp.rolling(p).mean()/atr.replace(0,1)
    dim=100*dmm.rolling(p).mean()/atr.replace(0,1)
    dx=100*(dip-dim).abs()/(dip+dim).replace(0,1)
    return dx.rolling(p).mean().fillna(20),dip.fillna(20),dim.fillna(20)

def calc_ichimoku(highs,lows):
    h=pd.Series(highs);l=pd.Series(lows)
    t=(h.rolling(9).max()+l.rolling(9).min())/2
    k=(h.rolling(26).max()+l.rolling(26).min())/2
    sa=((t+k)/2).shift(26)
    sb=((h.rolling(52).max()+l.rolling(52).min())/2).shift(26)
    return t,k,sa,sb

def find_pivots(prices,left=3,right=3):
    lo=[];hi=[]
    for i in range(left,len(prices)-right):
        if all(prices[i]<=prices[i-j] for j in range(1,left+1)) and \
           all(prices[i]<=prices[i+j] for j in range(1,right+1)): lo.append(i)
        if all(prices[i]>=prices[i-j] for j in range(1,left+1)) and \
           all(prices[i]>=prices[i+j] for j in range(1,right+1)): hi.append(i)
    return lo,hi

def score_signal(cur_rsi,prices,highs_d,lows_d,r,macd,msig,mhist,lows,highs,vols,adx,dip,dim):
    score=50;patterns=[];reasons=[]
    p=prices;cur=p[-1]
    e20=calc_ema(p,20);e60=calc_ema(p,60)

    if cur_rsi<20:   score+=30;patterns.append("RSI 극과매도");reasons.append(f"RSI {cur_rsi:.1f} 극과매도")
    elif cur_rsi<30: score+=15;patterns.append("RSI 과매도");reasons.append(f"RSI {cur_rsi:.1f} 과매도")
    elif cur_rsi>80: score-=30;patterns.append("RSI 극과매수");reasons.append(f"RSI {cur_rsi:.1f} 극과매수")
    elif cur_rsi>70: score-=15;patterns.append("RSI 과매수");reasons.append(f"RSI {cur_rsi:.1f} 과매수")

    if cur>e20.iloc[-1]>e60.iloc[-1]: score+=10;patterns.append("단기 정배열")
    elif cur<e20.iloc[-1]<e60.iloc[-1]: score-=10;patterns.append("단기 역배열")
    if len(e20)>=5:
        if e20.iloc[-1]>e60.iloc[-1] and e20.iloc[-4]<=e60.iloc[-4]:
            score+=20;patterns.append("골든크로스 ★");reasons.append("EMA 골든크로스")
        elif e20.iloc[-1]<e60.iloc[-1] and e20.iloc[-4]>=e60.iloc[-4]:
            score-=20;patterns.append("데드크로스 ★");reasons.append("EMA 데드크로스")

    if len(macd)>=3:
        cm=macd.iloc[-1];cs=msig.iloc[-1];ch=mhist.iloc[-1];ph=mhist.iloc[-2]
        if cm>cs and macd.iloc[-2]<=msig.iloc[-2]: score+=18;patterns.append("MACD 골든크로스");reasons.append("MACD 상향 돌파")
        elif cm<cs and macd.iloc[-2]>=msig.iloc[-2]: score-=18;patterns.append("MACD 데드크로스");reasons.append("MACD 하향 돌파")
        if ch>0 and ph<=0: score+=10;patterns.append("MACD 히스트↑")
        elif ch<0 and ph>=0: score-=10;patterns.append("MACD 히스트↓")

    bb_u,bb_m,bb_l=calc_bb(p)
    if cur<bb_l.iloc[-1]: score+=15;patterns.append("BB 하단 이탈");reasons.append("BB 하단 반등 가능")
    elif cur>bb_u.iloc[-1]: score-=15;patterns.append("BB 상단 이탈");reasons.append("BB 상단 과열")

    ca=adx.iloc[-1]
    if ca>40:
        if dip.iloc[-1]>dim.iloc[-1]: score+=12;patterns.append(f"강한 상승추세 ADX{ca:.0f}");reasons.append(f"ADX{ca:.0f} 상승 추세")
        else: score-=12;patterns.append(f"강한 하락추세 ADX{ca:.0f}");reasons.append(f"ADX{ca:.0f} 하락 추세")

    bull_div=False;bear_div=False
    if len(lows)>=2:
        l1,l2=lows[-2],lows[-1]
        if p[l2]<p[l1] and r.iloc[l2]>r.iloc[l1]:
            bull_div=True;score+=25;patterns.append("강세 다이버전스 ★★");reasons.append("강세 다이버전스: 반등 예상")
    if len(highs)>=2:
        h1,h2=highs[-2],highs[-1]
        if p[h2]>p[h1] and r.iloc[h2]<r.iloc[h1]:
            bear_div=True;score-=25;patterns.append("약세 다이버전스 ★★");reasons.append("약세 다이버전스: 하락 예상")

    if len(p)>=120:
        rec=p[-120:]
        lv1,lv2=min(rec[:60]),min(rec[60:])
        if abs(lv1-lv2)/max(lv1,lv2)<0.025: score+=12;patterns.append("W 패턴 (이중바닥)");reasons.append("W 패턴 반등")
        hv1,hv2=max(rec[:60]),max(rec[60:])
        if abs(hv1-hv2)/max(hv1,hv2)<0.025: score-=12;patterns.append("M 패턴 (이중천장)");reasons.append("M 패턴 조정")

    if len(vols)>=20:
        avg=sum(vols[-20:])/20;vr=vols[-1]/avg
        if p[-1]>p[-2] and vr>1.5: score+=12;patterns.append("상승+거래량↑");reasons.append(f"가격↑ 거래량 {vr:.1f}배")
        elif p[-1]<p[-2] and vr>2.0: score+=10;patterns.append("패닉셀 (반등 가능)");reasons.append("패닉셀 감지")
        elif p[-1]<p[-2] and vr>1.5: score-=8;patterns.append("하락+거래량↑")

    score=max(0,min(100,score))
    if bull_div and score<48: grade="숏추세 (단기롱주목)"
    elif bear_div and score>=48: grade="롱추세 (단기숏주목)"
    elif score>=88: grade="롱 5단계 ★★★ 즉시진입"
    elif score>=82: grade="롱 4단계 ★★  강력진입"
    elif score>=75: grade="롱 3단계 ★   진입권장"
    elif score>=68: grade="롱 2단계      진입준비"
    elif score>=60: grade="롱 1단계      관심구간"
    elif score>=48: grade="중립          관망"
    elif score>=40: grade="숏 1단계      관심구간"
    elif score>=33: grade="숏 2단계      진입준비"
    elif score>=26: grade="숏 3단계 ★   진입권장"
    elif score>=20: grade="숏 4단계 ★★  강력진입"
    else:           grade="숏 5단계 ★★★ 즉시진입"
    return score,grade,patterns,reasons

@st.cache_data(ttl=30)
def tf_grade(symbol,tfname):
    try:
        _,_,h,l,p,v=get_klines(symbol,tfname,80)
        rr=float(calc_rsi(p).iloc[-1]);e20=calc_ema(p,20);e60=calc_ema(p,60)
        m,ms,_=calc_macd(p);av,dp,dm=calc_adx(h,l,p)
        sc=50
        if rr<30: sc+=15
        elif rr>70: sc-=15
        if p[-1]>e20.iloc[-1]>e60.iloc[-1]: sc+=10
        elif p[-1]<e20.iloc[-1]<e60.iloc[-1]: sc-=10
        if m.iloc[-1]>ms.iloc[-1]: sc+=8
        else: sc-=8
        sc=max(0,min(100,sc))
        if sc>=75: return "롱 3~5단계","#26A69A"
        elif sc>=60: return "롱 1~2단계","#26A69A"
        elif sc>=40: return "중립","#F5CB4B"
        elif sc>=25: return "숏 1~2단계","#EF5350"
        else: return "숏 3~5단계","#EF5350"
    except: return "--","#787B86"

def pf(v):
    if not v: return "--"
    return f"{v:,.0f}" if v>=100 else f"{v:,.4f}"

def make_chart(dates,opens,highs_d,lows_d,closes,vols,
               e20,e60,bb_u,bb_l,tenkan,kijun,span_a,span_b,
               r,macd,msig,mhist,lows_i,highs_i,cur_price,entry,show):

    fig=make_subplots(rows=3,cols=1,shared_xaxes=True,
                      row_heights=[0.6,0.2,0.2],vertical_spacing=0.03,
                      subplot_titles=["","RSI","MACD"])
    fig.update_layout(
        paper_bgcolor="#131722",plot_bgcolor="#1a1e2e",
        font=dict(color="#D1D4DC",size=11),
        xaxis_rangeslider_visible=False,
        legend=dict(bgcolor="#1a1e2e",bordercolor="#2A2E39",orientation="h",y=1.02),
        height=680,margin=dict(l=0,r=90,t=10,b=0))

    # 캔들
    fig.add_trace(go.Candlestick(
        x=dates,open=opens,high=highs_d,low=lows_d,close=closes,name="캔들",
        increasing_fillcolor="#26A69A",increasing_line_color="#26A69A",
        decreasing_fillcolor="#EF5350",decreasing_line_color="#EF5350",
        increasing_line_width=1,decreasing_line_width=1),row=1,col=1)

    if show.get("EMA",True):
        fig.add_trace(go.Scatter(x=dates,y=e20.values,name="EMA20",
            line=dict(color="#2196F3",width=1.2)),row=1,col=1)
        fig.add_trace(go.Scatter(x=dates,y=e60.values,name="EMA60",
            line=dict(color="#FF9800",width=1.2)),row=1,col=1)

    if show.get("볼린저밴드",True):
        fig.add_trace(go.Scatter(x=dates,y=bb_u.values,name="BB상단",
            line=dict(color="rgba(33,150,243,0.4)",width=0.8,dash="dash")),row=1,col=1)
        fig.add_trace(go.Scatter(x=dates,y=bb_l.values,name="BB하단",
            fill="tonexty",fillcolor="rgba(33,150,243,0.05)",
            line=dict(color="rgba(33,150,243,0.4)",width=0.8,dash="dash")),row=1,col=1)

    if show.get("일목구름",True):
        fig.add_trace(go.Scatter(x=dates,y=tenkan.values,name="전환선",
            line=dict(color="#E91E63",width=0.9)),row=1,col=1)
        fig.add_trace(go.Scatter(x=dates,y=kijun.values,name="기준선",
            line=dict(color="#FF5722",width=0.9)),row=1,col=1)
        vd=[(d,a,b) for d,a,b in zip(dates,span_a.values,span_b.values)
            if not (pd.isna(a) or pd.isna(b))]
        if vd:
            xd,xa,xb=zip(*vd)
            fig.add_trace(go.Scatter(x=xd,y=xa,name="선행A",
                line=dict(color="rgba(38,166,154,0.3)",width=0.5)),row=1,col=1)
            fig.add_trace(go.Scatter(x=xd,y=xb,name="선행B",
                fill="tonexty",fillcolor="rgba(38,166,154,0.07)",
                line=dict(color="rgba(239,83,80,0.3)",width=0.5)),row=1,col=1)

    # 목표/손절
    fig.add_hline(y=entry["tp1"],line_color="#26A69A",line_dash="dash",line_width=0.9,row=1,col=1,
                 annotation_text=f"1차목표 {pf(entry['tp1'])}",annotation_position="right",
                 annotation_font_color="#26A69A")
    fig.add_hline(y=entry["tp2"],line_color="#1a7a6e",line_dash="dash",line_width=0.8,row=1,col=1,
                 annotation_text=f"2차목표 {pf(entry['tp2'])}",annotation_position="right",
                 annotation_font_color="#1a7a6e")
    fig.add_hline(y=entry["stop"],line_color="#EF5350",line_dash="dash",line_width=0.9,row=1,col=1,
                 annotation_text=f"손절 {pf(entry['stop'])}",annotation_position="right",
                 annotation_font_color="#EF5350")
    fig.add_hline(y=cur_price,line_color="#2196F3",line_width=0.9,row=1,col=1,
                 annotation_text=f"현재 {pf(cur_price)}",annotation_position="right",
                 annotation_font_color="white")

    # L/H 마커
    if len(lows_i)>=2:
        l1,l2=lows_i[-2],lows_i[-1]
        fig.add_trace(go.Scatter(x=[dates[l1],dates[l2]],y=[closes[l1],closes[l2]],
            mode="markers+lines+text",text=["L1","L2"],textposition="bottom center",
            marker=dict(color="#26A69A",size=10,symbol="triangle-up"),
            line=dict(color="#26A69A",width=1.2,dash="dash"),name="저점"),row=1,col=1)
    if len(highs_i)>=2:
        h1,h2=highs_i[-2],highs_i[-1]
        fig.add_trace(go.Scatter(x=[dates[h1],dates[h2]],y=[closes[h1],closes[h2]],
            mode="markers+lines+text",text=["H1","H2"],textposition="top center",
            marker=dict(color="#EF5350",size=10,symbol="triangle-down"),
            line=dict(color="#EF5350",width=1.2,dash="dash"),name="고점"),row=1,col=1)

    # RSI
    rsi_v=r.values
    fig.add_trace(go.Scatter(x=dates,y=rsi_v,name="RSI",
        line=dict(color="#9C27B0",width=1.0)),row=2,col=1)
    fig.add_hline(y=70,line_color="#EF5350",line_dash="dash",line_width=0.7,row=2,col=1)
    fig.add_hline(y=30,line_color="#26A69A",line_dash="dash",line_width=0.7,row=2,col=1)

    # MACD
    colors=["#26A69A" if v>=0 else "#EF5350" for v in mhist.values]
    fig.add_trace(go.Bar(x=dates,y=mhist.values,name="히스토그램",
        marker_color=colors,opacity=0.6),row=3,col=1)
    fig.add_trace(go.Scatter(x=dates,y=macd.values,name="MACD",
        line=dict(color="#2196F3",width=0.9)),row=3,col=1)
    fig.add_trace(go.Scatter(x=dates,y=msig.values,name="Signal",
        line=dict(color="#FF9800",width=0.9)),row=3,col=1)

    for i in range(1,4):
        fig.update_xaxes(gridcolor="#1e2535",showgrid=True,row=i,col=1)
        fig.update_yaxes(gridcolor="#1e2535",showgrid=True,row=i,col=1)
    fig.update_yaxes(fixedrange=False)
    return fig

def main():
    with st.sidebar:
        st.markdown("## 📈 TradingTerminal Pro")
        st.caption(f"업데이트: {datetime.now().strftime('%H:%M:%S')}")
        st.divider()
        sym=st.selectbox("코인 선택",SYMBOLS,index=0)
        tf =st.selectbox("시간봉",list(INTERVALS.keys()),index=5)
        rng=st.selectbox("표시 범위",list(RANGES.keys()),index=1)
        st.divider()
        st.markdown("**보조지표**")
        show={
            "EMA":         st.checkbox("EMA 20/60",value=True),
            "볼린저밴드":   st.checkbox("볼린저밴드",value=True),
            "일목구름":    st.checkbox("일목구름",value=True),
        }
        st.divider()
        auto=st.selectbox("자동 갱신",["끄기","10초","30초","1분","5분"])
        st.button("🔄 지금 갱신")

    # 데이터 로드
    try:
        iv=INTERVALS[tf]; limit=RANGES[rng]
        dates,opens,highs_d,lows_d,closes,vols=get_klines(sym,iv,limit)
        r=calc_rsi(closes); macd,msig,mhist=calc_macd(closes)
        e20=calc_ema(closes,20); e60=calc_ema(closes,60)
        bb_u,bb_m,bb_l=calc_bb(closes)
        adx_v,dip,dim=calc_adx(highs_d,lows_d,closes)
        tenkan,kijun,span_a,span_b=calc_ichimoku(highs_d,lows_d)
        lows_i,highs_i=find_pivots(closes)
        cur_rsi=float(r.iloc[-1]); cur=closes[-1]
        chg=(closes[-1]-closes[-2])/closes[-2]*100 if len(closes)>1 else 0
        score,grade,patterns,reasons=score_signal(
            cur_rsi,closes,highs_d,lows_d,r,macd,msig,mhist,
            lows_i,highs_i,vols,adx_v,dip,dim)
        avg_vol=sum(vols[-20:])/20 if len(vols)>=20 else vols[-1]
        is_long="롱" in grade
        entry={
            "tp1": cur*(1.03 if is_long else 0.97),
            "tp2": cur*(1.06 if is_long else 0.94),
            "stop":cur*(0.97 if is_long else 1.03),
            "is_long":is_long,"rr1":2.0,"rr2":4.0
        }
        tf1,tf1c=tf_grade(sym,"15m"); tf4,tf4c=tf_grade(sym,"1h"); tfd,tdfc=tf_grade(sym,"4h")
    except Exception as e:
        st.error(f"오류: {e}"); return

    # 헤더
    c1,c2,c3,c4,c5=st.columns([3,1,1,1,2])
    chg_col="#26A69A" if chg>=0 else "#EF5350"
    with c1:
        st.markdown(f"""
        <div style='font-size:26px;font-weight:700;color:{chg_col}'>{sym}  {pf(cur)}</div>
        <div style='color:{chg_col};font-size:13px'>{'▲' if chg>=0 else '▼'} {abs(chg):.2f}%
        &nbsp;|&nbsp; 고가 {pf(max(highs_d[-24:]))} &nbsp;|&nbsp; 저가 {pf(min(lows_d[-24:]))}</div>
        """,unsafe_allow_html=True)
    with c2: st.metric("RSI",f"{cur_rsi:.1f}")
    with c3: st.metric("ADX",f"{float(adx_v.iloc[-1]):.0f}")
    with c4: st.metric("점수",f"{score}/100")
    with c5:
        gc="long" if "롱" in grade else "short" if "숏" in grade else "neutral"
        st.markdown(f"<div class='signal-box {gc}-signal'><b style='font-size:15px'>{grade}</b></div>",
                   unsafe_allow_html=True)

    # 차트
    fig=make_chart(dates,opens,highs_d,lows_d,closes,vols,
                   e20,e60,bb_u,bb_l,tenkan,kijun,span_a,span_b,
                   r,macd,msig,mhist,lows_i,highs_i,cur,entry,show)
    st.plotly_chart(fig,use_container_width=True,config={"scrollZoom":True,"displayModeBar":True})

    # 탭
    tab1,tab2,tab3,tab4=st.tabs(["📊 분석","🎯 진입가","🔍 스캐너","🕐 멀티TF"])

    with tab1:
        c1,c2,c3=st.columns(3)
        with c1:
            st.markdown("**분석 근거**")
            for txt in reasons[:5]:
                ic="🟢" if any(x in txt for x in ["상승","반등","강세","골든"]) else \
                   "🔴" if any(x in txt for x in ["하락","조정","약세","데드"]) else "🟡"
                st.markdown(f"{ic} {txt}")
        with c2:
            st.markdown("**감지 패턴**")
            for pat in patterns[:8]:
                ic="🟢" if any(x in pat for x in ["강세","골든","W","정배열","↑"]) else \
                   "🔴" if any(x in pat for x in ["약세","데드","M","역배열","↓"]) else "🟡"
                st.markdown(f"{ic} {pat}")
        with c3:
            st.markdown("**시장 상태**")
            vs="급증" if vols[-1]>avg_vol*2 else "증가" if vols[-1]>avg_vol*1.3 else "감소" if vols[-1]<avg_vol*0.7 else "보통"
            vol_c="🟢" if vs in ["급증","증가"] else "🔴" if vs=="감소" else "🟡"
            st.markdown(f"거래량: {vol_c} **{vs}**")
            st.markdown(f"변동성: {'높음' if abs(chg)>3 else '보통' if abs(chg)>1 else '낮음'}")
            st.markdown(f"업데이트: {datetime.now().strftime('%H:%M:%S')}")

    with tab2:
        c1,c2=st.columns(2)
        with c1:
            st.markdown("**진입가 자동 계산**")
            col="#26A69A" if is_long else "#EF5350"
            st.markdown(f"""
            <div class='info-card'>
                <div style='color:{col};font-weight:700;margin-bottom:8px'>
                    {'▲ 롱' if is_long else '▼ 숏'} 포지션
                </div>
                <div>진입구간: <b>{pf(cur*0.997)} ~ {pf(cur*1.003)}</b></div>
                <div>1차 목표: <b style='color:#26A69A'>{pf(entry['tp1'])}</b> (+3%)</div>
                <div>2차 목표: <b style='color:#26A69A'>{pf(entry['tp2'])}</b> (+6%)</div>
                <div>손절선:   <b style='color:#EF5350'>{pf(entry['stop'])}</b> (-3%)</div>
                <div style='margin-top:6px'>RR: <b style='color:#26A69A'>1차 1:2.0 &nbsp; 2차 1:4.0</b></div>
            </div>
            """,unsafe_allow_html=True)
        with c2:
            st.markdown("**멀티 타임프레임**")
            for lbl,gv,cv in [("단기 15M",tf1,tf1c),("중기 1H",tf4,tf4c),("장기 4H",tfd,tdfc)]:
                st.markdown(f"""
                <div class='info-card' style='display:flex;justify-content:space-between;align-items:center'>
                    <span style='color:#787B86'>{lbl}</span>
                    <span style='color:{cv};font-weight:700'>{gv}</span>
                </div>
                """,unsafe_allow_html=True)
            # TF 일치도
            grades=[tf1,tf4,tfd]
            long_n=sum(1 for g in grades if "롱" in g)
            short_n=sum(1 for g in grades if "숏" in g)
            if long_n==3:   align_txt="3/3 완전 일치 ★★★";align_c="#26A69A"
            elif long_n==2: align_txt="2/3 일치";align_c="#26A69A"
            elif short_n==3:align_txt="3/3 완전 일치 ★★★";align_c="#EF5350"
            elif short_n==2:align_txt="2/3 일치";align_c="#EF5350"
            else:           align_txt="⚠ 엇갈림";align_c="#F5CB4B"
            st.markdown(f"""
            <div class='info-card' style='text-align:center;margin-top:8px'>
                <span style='color:{align_c};font-weight:700'>TF 일치도: {align_txt}</span>
            </div>
            """,unsafe_allow_html=True)

    with tab3:
        sc_tf=st.selectbox("스캔 TF",["15M","1H","4H"],index=1,key="sc_tf")
        sc_filter=st.selectbox("필터",["전체","롱 3단계 이상","롱 4단계 이상","숏 3단계 이상","숏 4단계 이상","RR 2.0 이상"],key="sc_flt")
        if st.button("전체 코인 스캔 시작",key="scan"):
            results=[]
            pb=st.progress(0); st2=st.empty()
            for i,s in enumerate(SYMBOLS):
                st2.text(f"스캔 중... {s} ({i+1}/{len(SYMBOLS)})")
                try:
                    _,_,h,l,p,v=get_klines(s,INTERVALS[sc_tf],150)
                    rr=float(calc_rsi(p).iloc[-1])
                    m,ms,mh=calc_macd(p); av,dp,dm=calc_adx(h,l,p)
                    li,hi=find_pivots(p)
                    sc2,gr,_,_=score_signal(rr,p,h,l,calc_rsi(p),m,ms,mh,li,hi,v,av,dp,dm)
                    chg2=(p[-1]-p[-2])/p[-2]*100 if len(p)>1 else 0
                    # RR 계산
                    il="롱" in gr
                    tp1=p[-1]*(1.03 if il else 0.97); stp=p[-1]*(0.97 if il else 1.03)
                    rr_v=round(abs(tp1-p[-1])/abs(p[-1]-stp),1) if abs(p[-1]-stp)>0 else 0
                    results.append({
                        "코인":s,"현재가":pf(p[-1]),
                        "등락":f"{chg2:+.2f}%","신호":gr,
                        "점수":sc2,"RSI":f"{rr:.0f}","RR":f"1:{rr_v}"
                    })
                except: pass
                pb.progress((i+1)/len(SYMBOLS))
            pb.empty(); st2.empty()
            if results:
                df=pd.DataFrame(results)
                # 필터 적용
                if "롱 3단계 이상" in sc_filter:
                    df=df[df["신호"].str.contains("롱 3단계|롱 4단계|롱 5단계",na=False)]
                elif "롱 4단계 이상" in sc_filter:
                    df=df[df["신호"].str.contains("롱 4단계|롱 5단계",na=False)]
                elif "숏 3단계 이상" in sc_filter:
                    df=df[df["신호"].str.contains("숏 3단계|숏 4단계|숏 5단계",na=False)]
                elif "숏 4단계 이상" in sc_filter:
                    df=df[df["신호"].str.contains("숏 4단계|숏 5단계",na=False)]
                df=df.sort_values("점수",ascending=False)
                st.dataframe(df,use_container_width=True,hide_index=True)

    with tab4:
        st.markdown(f"**{sym} 타임프레임별 신호**")
        tfs=["1M","5M","15M","30M","1H","4H","1D"]
        cols=st.columns(len(tfs))
        for i,t in enumerate(tfs):
            with cols[i]:
                try:
                    gv,cv=tf_grade(sym,INTERVALS[t])
                    bg="#0d2b1d" if cv=="#26A69A" else "#2d0f0f" if cv=="#EF5350" else "#1a1a0a"
                    st.markdown(f"""
                    <div style='text-align:center;padding:10px;background:{bg};
                         border-radius:8px;border:1px solid {cv}'>
                        <div style='color:#787B86;font-size:12px'>{t}</div>
                        <div style='color:{cv};font-weight:700;font-size:13px;margin-top:4px'>{gv}</div>
                    </div>
                    """,unsafe_allow_html=True)
                except:
                    st.markdown(f"**{t}**: --")

    # 자동 갱신
    secs={"끄기":0,"10초":10,"30초":30,"1분":60,"5분":300}[auto]
    if secs>0:
        time.sleep(secs)
        st.rerun()

if __name__=="__main__":
    main()
