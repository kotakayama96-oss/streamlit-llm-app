from dotenv import load_dotenv

load_dotenv()

from typing import Literal
import streamlit as st

from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, AIMessage, SystemMessage

# ------------------------------
# LLM 呼び出し関数（要件: 入力テキストと選択値を引数に取り、回答文字列を返す）
# ------------------------------
ExpertKey = Literal["A", "B"]

def generate_answer(user_text: str, expert: ExpertKey) -> str:
	"""選択された専門家の役割に応じてシステムメッセージを切り替え、
	LangChain 経由で LLM 応答を返す。

	Args:
		user_text: 画面で入力されたテキスト
		expert: "A" または "B"（ラジオボタンの選択値）

	Returns:
		LLM からの回答テキスト
	"""

	# A/B の専門家プロファイル
	system_prompts = {
		"A": (
			"あなたは一流の『経営戦略コンサルタント』です。"
			"フレームワーク（3C/4P/5F/バリューチェーン等）を適切に用い、"
			"前提・仮説・打ち手を簡潔な箇条書きで提示してください。"
			"専門用語はできるだけ平易に言い換え、日本語で回答し、"
			"最後に30秒で読める要点サマリーを付けてください。"
		),
		"B": (
			"あなたは熟練の『データサイエンティスト』です。"
			"問題定義、指標設計、データ収集・前処理、モデル選定、検証、"
			"運用の観点で論理的に解説してください。"
			"必要に応じて数式・疑似コード・評価指標（Precision/Recall/F1等）を示し、"
			"実務上の注意点と次のアクションを提案してください。日本語で回答。"
		),
	}

	# Lesson8 スタイルに合わせた LLM の初期化とメッセージ構築
	llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0)

	messages = [
		SystemMessage(content=system_prompts[expert]),
		HumanMessage(content=user_text),
	]

	# 応答を取得
	result = llm(messages)
	# ChatOpenAI は BaseMessage を返すため .content に本文が入る
	return result.content if hasattr(result, "content") else str(result)

# ------------------------------
# Streamlit UI
# ------------------------------

st.title("専門家AIチャットデモ")
st.markdown(
	"""
	### アプリ概要
	このアプリは、入力したテキストに対して、選択した専門家（A: 経営戦略コンサルタント / B: データサイエンティスト）が回答するAIチャットデモです。<br>
	1. 下のラジオボタンで専門家の種類を選択<br>
	2. テキストを入力し「送信」ボタンを押すと、AIが専門家になりきって回答します。
	""",
	unsafe_allow_html=True
)

with st.form(key="chat_form"):
	expert = st.radio(
		"専門家を選択してください",
		options=["A", "B"],
		format_func=lambda x: "A: 経営戦略コンサルタント" if x == "A" else "B: データサイエンティスト",
		horizontal=True
	)
	user_text = st.text_area("質問内容を入力してください", height=100)
	submitted = st.form_submit_button("送信")

if submitted and user_text.strip():
	with st.spinner("AIが回答中..."):
		try:
			answer = generate_answer(user_text, expert)
			st.success("AIの回答:")
			st.write(answer)
		except Exception as e:
			st.error(f"エラーが発生しました: {e}")