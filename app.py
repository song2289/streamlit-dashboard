
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss

st.set_page_config(page_title="OT → PT 전환 분석", page_icon="📊", layout="wide")
st.title("피트니스센터 OT → PT 등록 전환 분석")
st.caption("People Analytics | U2026536 송미령 | 과제용 가상데이터 500건")

@st.cache_data
def load_data():
    return pd.read_csv("ot_pt_synthetic_500.csv")

df = load_data()
features = ["X1_상담시간_분","X2_목표수립_여부","X3_자격증_보유수","X4_트레이너경력_개월","C1_회원연령_세","C2_사전구매의도_1to5"]
target = "Y_PT등록_여부"
labels = {
    "X1_상담시간_분":"상담시간(분)",
    "X2_목표수립_여부":"목표수립 여부",
    "X3_자격증_보유수":"자격증 보유 수",
    "X4_트레이너경력_개월":"트레이너 경력(개월)",
    "C1_회원연령_세":"회원 연령(세)",
    "C2_사전구매의도_1to5":"사전 구매의도(1~5)"
}
st.warning("데이터 고지: 이 자료는 실제 회원·센터 기록이 아닌 연구자가 제공한 과제용 가상데이터입니다. 결과를 실제 센터 성과나 인과효과로 해석하지 마세요.")

with st.sidebar:
    st.header("분석 필터")
    goals = st.multiselect("목표 수립", [0,1], default=[0,1], format_func=lambda x:"수립" if x==1 else "미수립")
    registered = st.multiselect("PT 등록 여부", [0,1], default=[0,1], format_func=lambda x:"등록" if x==1 else "미등록")
    age_range = st.slider("회원 연령 범위", int(df.C1_회원연령_세.min()), int(df.C1_회원연령_세.max()), (int(df.C1_회원연령_세.min()),int(df.C1_회원연령_세.max())))
    st.caption("필터는 현재 화면의 기술통계·관계 분석에 적용됩니다. 예측모형은 전체 500건으로 학습합니다.")

f = df[
    df["X2_목표수립_여부"].isin(goals) &
    df[target].isin(registered) &
    df["C1_회원연령_세"].between(age_range[0],age_range[1])
].copy()

tab1, tab2, tab3, tab4, tab5 = st.tabs(["① 종합 현황","② 요인 관계","③ 예측모형","④ 등록확률 시뮬레이터","⑤ 이론·윤리·AI 기록"])

with tab1:
    st.subheader("핵심 지표")
    if len(f)==0:
        st.info("선택한 필터에 해당하는 데이터가 없습니다.")
    else:
        c1,c2,c3,c4=st.columns(4)
        c1.metric("필터 적용 OT 건수",f"{len(f):,}건")
        c2.metric("PT 등록률",f"{f[target].mean()*100:.1f}%")
        c3.metric("목표 수립률",f"{f['X2_목표수립_여부'].mean()*100:.1f}%")
        c4.metric("평균 상담시간",f"{f['X1_상담시간_분'].mean():.1f}분")
        st.subheader("목표 수립 여부별 등록률")
        by_goal=f.groupby("X2_목표수립_여부")[target].agg(["count","mean"]).reset_index()
        by_goal["목표 수립"] = by_goal["X2_목표수립_여부"].map({0:"미수립",1:"수립"})
        st.dataframe(by_goal[["목표 수립","count","mean"]].rename(columns={"count":"OT 건수","mean":"등록률"}).style.format({"등록률":"{:.1%}"}), use_container_width=True)
        st.bar_chart(by_goal.set_index("목표 수립")["mean"])
        st.caption("필터 적용 수치이며, 관찰된 차이는 인과효과를 의미하지 않습니다.")

with tab2:
    st.subheader("PT 등록과의 상관관계")
    corr=f[features+[target]].corr(numeric_only=True)[target].drop(target).sort_values(ascending=False)
    corr.index=[labels.get(x,x) for x in corr.index]
    st.bar_chart(corr)
    st.dataframe(corr.rename("Pearson r").to_frame().style.format("{:.3f}"),use_container_width=True)
    st.markdown("**해석:** 상관계수는 두 변수의 선형적 동행 정도입니다. 0/1 등록 변수와의 상관은 점이연 상관으로 해석할 수 있으며, 원인·결과를 확정하지 않습니다.")
    st.subheader("변수별 분포")
    chosen=st.selectbox("분포를 볼 변수",features,format_func=lambda x:labels[x])
    st.bar_chart(f[chosen].value_counts().sort_index())

with tab3:
    st.subheader("모형 비교 및 변수 중요도")
    X=df[features]; y=df[target]
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    lr=LogisticRegression(max_iter=2000,random_state=42).fit(Xtr,ytr)
    rf=RandomForestClassifier(n_estimators=500,random_state=42,min_samples_leaf=3).fit(Xtr,ytr)
    rows=[]
    for name,m in [("로지스틱 회귀",lr),("랜덤 포레스트",rf)]:
        prob=m.predict_proba(Xte)[:,1]
        rows.append({"모형":name,"AUC":roc_auc_score(yte,prob),"정확도":accuracy_score(yte,m.predict(Xte)),"Brier":brier_score_loss(yte,prob)})
    st.dataframe(pd.DataFrame(rows).style.format({"AUC":"{:.3f}","정확도":"{:.1%}","Brier":"{:.3f}"}),use_container_width=True)
    st.caption("층화 80:20 분할, random_state=42. 검증표본은 100건이며 단일 분할 결과이므로 성능의 불확실성이 큽니다.")
    st.subheader("랜덤 포레스트 변수 중요도")
    imp=pd.Series(rf.feature_importances_,index=[labels[x] for x in features]).sort_values(ascending=False)
    st.bar_chart(imp)
    st.subheader("로지스틱 회귀 오즈비")
    sm_model=sm.Logit(y,sm.add_constant(X)).fit(disp=False)
    params=sm_model.params.drop("const")
    ci=sm_model.conf_int().loc[params.index]
    out=pd.DataFrame({"변수":[labels[x] for x in params.index],"오즈비":np.exp(params.values),"95% CI 하한":np.exp(ci[0].values),"95% CI 상한":np.exp(ci[1].values),"p값":sm_model.pvalues.loc[params.index].values})
    st.dataframe(out.style.format({"오즈비":"{:.3f}","95% CI 하한":"{:.3f}","95% CI 상한":"{:.3f}","p값":"{:.4f}"}),use_container_width=True)
    st.caption("오즈비는 확률 배수가 아닙니다. 회귀모형은 관찰된 가상자료의 관계를 요약하며 인과효과를 입증하지 않습니다.")

with tab4:
    st.subheader("OT 상담 프로필 시뮬레이터")
    st.write("아래 조건을 조정하면 전체 500건으로 학습한 로지스틱 회귀모형의 예측 등록확률이 표시됩니다.")
    a,b,c=st.columns(3)
    with a:
        minutes=st.slider("상담시간(분)",5.0,25.0,13.0,0.5)
        goal=st.selectbox("회원 목표 수립",["미수립","수립"])
    with b:
        cert=st.slider("자격증 보유 수",0,6,2)
        career=st.slider("트레이너 경력(개월)",1,70,24)
    with c:
        age=st.slider("회원 연령",20,59,35)
        intent=st.slider("사전 구매의도",1,5,3)
    model=LogisticRegression(max_iter=2000,random_state=42).fit(df[features],df[target])
    row=pd.DataFrame([[minutes,1 if goal=="수립" else 0,cert,career,age,intent]],columns=features)
    prob=model.predict_proba(row)[0,1]
    st.metric("모형상 예측 PT 등록확률",f"{prob*100:.1f}%")
    st.progress(float(prob))
    st.warning("시뮬레이터는 가상데이터에서 학습한 통계적 예측값입니다. 상담시간을 늘리거나 목표 수립을 체크하면 실제 등록률이 그만큼 인과적으로 상승한다는 뜻이 아닙니다. 고객에게 과도한 판매 압박을 주는 용도로 사용하지 마세요.")
    if goal=="미수립":
        st.info("코칭 아이디어: 회원의 운동 목적을 질문하고, 측정 가능한 단기 목표를 회원과 함께 합의해 기록하는 상담 절차를 연습합니다.")
    if minutes<10:
        st.info("코칭 아이디어: 체성분 수치 나열보다 회원이 이해할 수 있는 핵심 1~2개와 실행 가능한 운동 방향을 설명하도록 연습합니다.")
    if cert==0:
        st.info("코칭 아이디어: 자격증 개수만 늘리는 것이 아니라 직무 관련 교육, 안전한 지도, 설명 능력을 함께 확인합니다.")

with tab5:
    st.subheader("이론적 배경")
    st.markdown("""
**관계품질 관점:** Crosby, Evans & Cowles(1990)는 복합 서비스 판매에서 신뢰·만족과 전문성 및 관계 형성이 향후 거래와 연결될 수 있음을 설명합니다. 본 프로젝트에서는 OT 중 전문적 설명과 상담 행동을 살펴보는 배경으로 활용합니다.

**서비스 품질 관점:** Zeithaml, Berry & Parasuraman(1996)은 서비스 품질이 고객의 행동 의도와 유지·이탈 관련 행동과 연결될 수 있음을 제시합니다. 본 프로젝트는 OT 경험이 등록 결정과 관련되는지 탐색합니다.

**목표설정이론:** Locke & Latham(2002)은 구체적 목표가 행동과 수행에 영향을 미치는 과정을 정리합니다. 회원과 측정 가능한 운동 목표를 합의하는 행동이 등록 여부와 어떤 관련이 있는지 가설로 설정합니다.
""")
    st.subheader("AI 활용·검증 기록")
    st.markdown("""
- 기획: 연구질문·변수정의·보고서 구조 정리에 생성형 AI를 보조적으로 사용.
- 코딩: pandas, statsmodels, scikit-learn 코드 초안과 오류 점검에 AI 활용.
- 검증: 원본 엑셀의 행 수·변수명·등록 건수와 코드 계산 결과 대조, 회귀계수·오즈비·AUC 재계산.
- 보안: 실제 회원의 이름·연락처·건강정보는 사용하지 않고 가상데이터만 사용.
- 책임: AI가 제안한 해석과 참고문헌을 연구자가 원자료 및 학술지 서지정보와 대조.
""")
    st.subheader("자료 및 한계")
    st.write("자료: 연구자가 제공한 「피플애널리틱스_가상데이터_500건.xlsx」의 가상 OT 세션 500건. 실제 회원 기록이 아닙니다.")
    st.write("한계: 트레이너 ID가 없어 트레이너별 성과 비교 불가, 실제 고객 구매력·가격·센터환경 등 누락변수, 1회 train/test 분할의 변동성, 관찰자료의 인과추론 한계.")
    st.write("윤리: 예측값을 개인 인사평가·채용 자동화·고객 압박에 직접 사용하지 않고 교육 개선을 위한 보조자료로만 활용합니다.")
