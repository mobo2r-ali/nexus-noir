import streamlit as st


def apply_custom_styles():
    st.html("""
    <style>
    :root { --ink:#f1f0eb; --muted:#aaadb3; --line:#2b2d30; --panel:#121315; --lime:#c4f762; }
    .stApp,.stApp p,.stApp textarea,.stApp input,.stApp h1,.stApp h2,.stApp h3 {
        font-family:"Segoe UI",Tahoma,Arial,sans-serif;
    }
    .stApp h1 {font-size:2rem;letter-spacing:normal}
    .noir-logo,.stApp h1.chapter {font:normal 28px/1.18 Georgia,Tahoma,serif;letter-spacing:-1px}
    .stApp h1.chapter {font-size:clamp(30px,3.6vw,44px);padding:12px 0 18px;overflow-wrap:anywhere}
    .stApp h1.chapter:dir(rtl){font-family:Tahoma,sans-serif;letter-spacing:normal;line-height:1.65}
    [data-testid=stHeader]{background:transparent;height:3rem}
    [data-testid=stMainBlockContainer],[data-testid=stBottomBlockContainer]{
        max-width:940px;padding-inline:clamp(16px,4vw,36px);margin:auto;
    }
    [data-testid=stMainBlockContainer]{padding-top:3rem}
    [data-testid=stMainBlockContainer]:has(.st-key-noir_bar),[data-testid=stBottomBlockContainer]{max-width:780px}
    [data-testid=stSidebar]{background:var(--panel);border-right:1px solid var(--line)}
    [data-testid=stSidebarUserContent]{padding:1rem}
    [data-testid=stSidebar] [data-testid=stVerticalBlock]{gap:4px}
    [data-testid=stSidebar] .noir-logo{margin-bottom:18px}
    [data-testid=stSidebar] [data-testid=stCaptionContainer],.st-key-noir_studio [data-testid=stCaptionContainer]{
        margin:20px 10px 6px;letter-spacing:1.5px
    }
    [data-testid=stCaptionContainer] p{font-size:12px;color:var(--muted)}
    .stApp .stButton button,.stApp .stFormSubmitButton button{
        border-radius:10px;border:1px solid var(--line);background:#191a1d;color:var(--ink);min-height:40px
    }
    .stApp :is([data-testid=stSidebar],.st-key-noir_studio,.st-key-noir_bar,.st-key-noir_composer) .stButton button{
        justify-content:flex-start;background:transparent;border-color:transparent;text-align:start
    }
    .stApp .stButton button p{font-size:14px;unicode-bidi:plaintext}
    [data-testid=stSidebar] button p{white-space:nowrap;text-overflow:ellipsis;overflow:hidden;max-width:210px}
    .stApp .stButton button:hover{background:#25272a}
    .stApp .stButton button[kind=primary]{background:#20251c;color:var(--lime)}
    .stApp .st-key-new_chat button{background:var(--ink)!important;color:#101112!important;justify-content:center!important}
    .stApp button:focus-visible{outline:2px solid #eee;outline-offset:2px}
    .st-key-noir_studio{
        position:fixed;inset:0 0 0 auto;width:224px!important;overflow-y:auto;z-index:999995;
        background:var(--panel);border-left:1px solid var(--line);padding:32px 14px 24px;
    }
    .st-key-noir_studio h3{font:600 17px "Segoe UI",sans-serif}
    @media(min-width:1050px){
        [data-testid=stMain]:has(.st-key-noir_studio){margin-right:224px}
        .stApp:has(.st-key-noir_studio) [data-testid=stBottom]{padding-right:224px}
    }
    [data-testid=stChatMessage]{background:none;padding:0;min-width:0;gap:12px}
    [data-testid=stChatMessage]:has([data-testid=stChatMessageAvatarUser]){
        border-right:3px solid #777a80;padding-right:16px;border-radius:0
    }
    [data-testid=stChatMessageAvatarUser]{display:none}
    [data-testid=stChatMessageAvatarAssistant]{background:#191a1c;color:var(--ink);border-radius:50%}
    [data-testid=stChatMessage] :is(p,li,blockquote),.stApp textarea{
        unicode-bidi:plaintext;overflow-wrap:anywhere;line-height:1.95;text-align:start
    }
    [data-testid=stChatMessage] [data-testid=stVerticalBlock]{gap:4px}
    .stApp pre,.stApp code{direction:ltr;unicode-bidi:isolate;font-family:Consolas,monospace}
    .stApp pre{overflow-x:auto;text-align:left;border:1px solid var(--line);border-radius:10px}
    .st-key-noir_composer{border-top:1px solid var(--line);padding:8px 0}
    .st-key-noir_composer [data-testid=stChatInput],.st-key-noir_composer [data-baseweb=textarea]{
        border:none;background:transparent;box-shadow:none
    }
    .st-key-noir_composer textarea{font-size:16px;line-height:1.55}
    .st-key-noir_composer [data-testid=stChatInputSubmitButton]{
        background:var(--lime);color:#101112;border-radius:50%;width:40px;height:40px
    }
    .st-key-noir_composer [data-testid=stHorizontalBlock]{gap:4px}
    .st-key-wave{margin-left:auto;width:120px!important}
    .st-key-wave button{width:120px!important;padding:4px!important;justify-content:center!important}
    .st-key-noir_studio{gap:6px!important}
    .st-key-noir_composer [data-testid=stChatInput] > div{background:transparent;border-color:transparent}
    .st-key-noir_composer [data-testid=stChatInput]:focus-within > div{border-color:#52555a}
    .st-key-noir_studio .stButton button{justify-content:flex-start!important}
    @media(max-width:390px){
        .st-key-wave,.st-key-wave button{width:84px!important}
        .st-key-noir_composer [data-testid=stHorizontalBlock]{gap:0}
    }
    .st-key-wave button::before{
        content:"";display:block;flex:none;width:102px;height:32px;background:linear-gradient(#c4f762 0 0) 0px center/2px 3px,linear-gradient(#c4f762 0 0) 3px center/2px 3px,linear-gradient(#c4f762 0 0) 6px center/2px 4px,linear-gradient(#c4f762 0 0) 9px center/2px 4px,linear-gradient(#c4f762 0 0) 12px center/2px 5px,linear-gradient(#c4f762 0 0) 15px center/2px 8px,linear-gradient(#c4f762 0 0) 18px center/2px 5px,linear-gradient(#c4f762 0 0) 21px center/2px 13px,linear-gradient(#c4f762 0 0) 24px center/2px 7px,linear-gradient(#c4f762 0 0) 27px center/2px 15px,linear-gradient(#c4f762 0 0) 30px center/2px 13px,linear-gradient(#c4f762 0 0) 33px center/2px 13px,linear-gradient(#c4f762 0 0) 36px center/2px 22px,linear-gradient(#c4f762 0 0) 39px center/2px 10px,linear-gradient(#c4f762 0 0) 42px center/2px 27px,linear-gradient(#c4f762 0 0) 45px center/2px 12px,linear-gradient(#c4f762 0 0) 48px center/2px 24px,linear-gradient(#c4f762 0 0) 51px center/2px 20px,linear-gradient(#c4f762 0 0) 54px center/2px 16px,linear-gradient(#c4f762 0 0) 57px center/2px 26px,linear-gradient(#c4f762 0 0) 60px center/2px 10px,linear-gradient(#c4f762 0 0) 63px center/2px 25px,linear-gradient(#c4f762 0 0) 66px center/2px 11px,linear-gradient(#c4f762 0 0) 69px center/2px 17px,linear-gradient(#c4f762 0 0) 72px center/2px 14px,linear-gradient(#c4f762 0 0) 75px center/2px 9px,linear-gradient(#c4f762 0 0) 78px center/2px 13px,linear-gradient(#c4f762 0 0) 81px center/2px 6px,linear-gradient(#c4f762 0 0) 84px center/2px 9px,linear-gradient(#c4f762 0 0) 87px center/2px 5px,linear-gradient(#c4f762 0 0) 90px center/2px 5px,linear-gradient(#c4f762 0 0) 93px center/2px 4px,linear-gradient(#c4f762 0 0) 96px center/2px 3px,linear-gradient(#c4f762 0 0) 99px center/2px 3px;background-repeat:no-repeat
    }
    [data-testid=stMetric]{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px}
    [data-testid=stHorizontalBlock]:has([data-testid=stMetric]){
        display:grid;grid-template-columns:repeat(auto-fit,minmax(136px,1fr))
    }
    [data-testid=stHorizontalBlock]:has([data-testid=stMetric]) [data-testid=stColumn]{width:100%!important;min-width:0!important}
    @media(max-width:740px){
        .st-key-noir_bar [data-testid=stCaptionContainer]{display:none}
        .st-key-noir_studio{width:min(86vw,290px)!important;box-shadow:-12px 0 50px #0009}
        .stApp .stButton button{min-height:44px}
        .st-key-noir_composer{padding-bottom:max(4px,env(safe-area-inset-bottom))}
        .st-key-wave button::before{zoom:.72}
        [data-testid=stChatMessage]{gap:6px}
    }
    </style>
    """)
