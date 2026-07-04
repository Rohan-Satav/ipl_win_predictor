"""
app.py
-------
Streamlit UI for the IPL Win Predictor.

Run with:
    streamlit run app.py
"""

import os

import joblib
import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, 'model', 'pipe.pkl')

TEAMS = sorted([
    'Chennai Super Kings',
    'Mumbai Indians',
    'Royal Challengers Bangalore',
    'Kolkata Knight Riders',
    'Punjab Kings',
    'Rajasthan Royals',
    'Delhi Capitals',
    'Sunrisers Hyderabad',
    'Gujarat Titans',
    'Lucknow Super Giants',
])

CITIES = sorted([
    'Mumbai', 'Chennai', 'Bangalore', 'Kolkata', 'Delhi', 'Hyderabad',
    'Jaipur', 'Mohali', 'Ahmedabad', 'Lucknow', 'Pune', 'Dharamsala',
    'Visakhapatnam', 'Indore', 'Cuttack', 'Raipur', 'Ranchi', 'Nagpur',
])


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)


def main():
    st.set_page_config(page_title='IPL Win Predictor', page_icon='🏏', layout='centered')
    st.title('🏏 IPL Win Predictor')

    pipe = load_model()
    if pipe is None:
        st.error(
            'No trained model found. Run these first from the project root:\n\n'
            '1. `python data/generate_data.py`\n'
            '2. `python model/train_model.py`'
        )
        st.stop()

    col1, col2 = st.columns(2)
    with col1:
        batting_team = st.selectbox('Select the batting team', TEAMS, index=TEAMS.index('Kolkata Knight Riders'))
    with col2:
        bowling_options = [t for t in TEAMS if t != batting_team]
        bowling_team = st.selectbox('Select the bowling team', bowling_options,
                                     index=bowling_options.index('Mumbai Indians') if 'Mumbai Indians' in bowling_options else 0)

    city = st.selectbox('Select host city', CITIES, index=CITIES.index('Mumbai'))

    target = st.number_input('Target', min_value=1, max_value=350, value=156, step=1)

    col3, col4, col5 = st.columns(3)
    with col3:
        score = st.number_input('Score', min_value=0, max_value=int(target), value=78, step=1)
    with col4:
        overs_completed = st.number_input('Overs completed', min_value=0.0, max_value=19.5, value=9.0, step=0.1, format='%.1f')
    with col5:
        wickets_out = st.number_input('Wickets out', min_value=0, max_value=9, value=2, step=1)

    predict = st.button('Predict Probability', use_container_width=True)

    if predict:
        balls_bowled = int(round(overs_completed * 6))
        balls_left = max(1, 120 - balls_bowled)
        runs_left = max(0, target - score)
        wickets_left = 10 - wickets_out
        crr = score / overs_completed if overs_completed > 0 else 0.0
        rrr = (runs_left * 6 / balls_left) if balls_left > 0 else 0.0

        if runs_left <= 0:
            batting_win_prob = 1.0
        elif wickets_left <= 0:
            batting_win_prob = 0.0
        else:
            input_df = pd.DataFrame([{
                'batting_team': batting_team,
                'bowling_team': bowling_team,
                'city': city,
                'target': target,
                'score': score,
                'overs_completed': overs_completed,
                'wickets_out': wickets_out,
                'runs_left': runs_left,
                'balls_left': balls_left,
                'wickets_left': wickets_left,
                'crr': round(crr, 2),
                'rrr': round(rrr, 2),
            }])
            batting_win_prob = pipe.predict_proba(input_df)[0][1]

        bowling_win_prob = 1 - batting_win_prob

        st.markdown('---')
        st.markdown(f'### {batting_team} - {batting_win_prob * 100:.0f}%')
        st.progress(float(batting_win_prob))
        st.markdown(f'### {bowling_team} - {bowling_win_prob * 100:.0f}%')

        with st.expander('Match situation details'):
            st.write(f'Runs needed: **{runs_left}** off **{balls_left}** balls')
            st.write(f'Wickets in hand: **{wickets_left}**')
            st.write(f'Current run rate: **{crr:.2f}**')
            st.write(f'Required run rate: **{rrr:.2f}**')


if __name__ == '__main__':
    main()
