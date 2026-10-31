# -*- coding: utf-8 -*-
"""
build_universe_v2.py
Compiles SUTRA-X Master Knowledge Universe v2.0
Combines:
  1. Base Sovereign Universe (3,650+ Q&A pairs with clean <|endoftext|>)
  2. Akash Gautam Literary & Philosophical Corpus (73 Poems, Articles, Stories)
Formatted in 4 multi-perspective angles:
  - Angle 1: Raw Continuous Literature (Prose / Chapters)
  - Angle 2: Conversational Title Recitation (English & Hinglish)
  - Angle 3: Thematic & Emotional Generation (Dard, Ishq, Bagawat, Tanhayi, Zindagi)
  - Angle 4: Intellectual & Philosophical Analysis
All strictly punctuated and terminated with <|endoftext|>.
"""

import os
import re
import tiktoken

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
UNIVERSE_V1_PATH = os.path.join(DATA_DIR, "sutra_knowledge_universe.txt")
AKASH_RAW_PATH = os.path.join(DATA_DIR, "akash_writings_raw.txt")
UNIVERSE_V2_PATH = os.path.join(DATA_DIR, "sutra_knowledge_universe_v2.txt")

# 1. Transliteration mapping for Hindi story 'Sleti' (Lines 456-621)
SLETI_TRANSLITERATION = """Title: Sleti (Grey)
Author: Akash Gautam

Kabhi-kabhi sochta hoon ki kala aur safed kya hai? Matlab, agar ek dikhta hai, toh doosra nahi dikhta. Par inke beech bhi toh kuch hai... shayad koi aur rang. Sleti (Grey). Insaan ke jaisa. Haan, aisa hi kuch hai.

Ye apna Arjun... mera bachpan ka dost. Ab ye poochoge ki main kaun? Toh bas ye jaan lo, shayad tumhari aawaaz. Ya ye shabd, ya ye scene, jo bhi tumhara man ho.

Waise baat ye hai ki aaj ye 'laat sahab' ja rahe hain ladki dekhne. Kyun? Kyunki janaab hain IAS Officer. Toh inhe jab ye training ke liye LBSNAA (Lal Bahadur Shastri National Academy of Administration) gaye the, toh wahan ek 'Priya' pasand aa gayi thi. Priya... jo sirf pasand nahi, zindagi ban chuki thi. Toh inhone usse wada toh kar diya tha ki ye use apni 'Priya' se 'Shrimati' banayenge. Ab kyunki mohabbat janaab ko training camp me hui thi, toh wahan 'Shrimati' bhi trainee hi thi. Wo bhi aaj pados ke zille ki District Collector hain.

Par janaab toh khauf khate hain... apne pitaji ki aawaaz se. Ab chahe 'swag' jungle ka raja hi kyun na ho jaye, par 'babbar sher' ki dahaad se darr toh lagega hi. Aur kahin babbar sher ki 'sherni' bhi sath ho, toh khauf aur do guna ho jata hai.

Toh bas, isi dahaad aur khauf ke sath, janaab aaj Delhi ja rahe hain.

Safed Ambassador car Delhi ki sadkon par reng rahi thi. Arjun peeche baitha tha, khidki se bahar dekhte hue. Uske kaano me earphone the, par unme gaane nahi, Priya ki aawaaz goonj rahi thi.

"Tum ja rahe ho, Arjun?" Kal raat Priya ne phone par poocha tha. Uski aawaaz me ek Collector ki sakhti nahi, ek premika ka darr tha.
"Jaana pad raha hai, Priya. Tum jaanti ho na... Maa-Babuji."
"Main bas ye jaanti hoon ki tum wahan 'haan' nahi kahoge. Wada karo, Arjun."
"Main tumse wada kaise tod sakta hoon? Kabhi nahi," Arjun ne wada kiya tha.

"Aa gaya ghar," Babuji ki bhaari aawaaz ne Arjun ko khyaalon se bahar kheench liya.
Ek aalishaan kothi ke saamne gaadi ruki. 'Verma Niwas' likha tha. Arjun ne apni jacket seedhi ki, chehre par ek jhooti, sakht muskaan odhi aur us wade ko yaad karte hue car se utra, jo usne Priya se kiya tha.

Andar ka mahaul kisi filmi set jaisa tha. Sofe, mehngi paintings aur usse bhi zyada mehnge dikhne wale log. "Arey aaiye, Samdhi ji," ek mote se dikhne wale aadmi ne Arjun ke Babuji ko gale lagaya.
"Ye hai hamari Riya."

Arjun ne nazar uthayi. Saamne lavender rang ke suit me ek ladki khadi thi. Khoobsurat, lekin uski aankhein... uski aankhein utni hi bujhi hui thi, jitni is waqt Arjun ki thi.
"Chai lijiye, beta." Riya ki maa ne tray aage badhayi.
"Ji, main chai nahi peeta," Arjun ne sakhti se, lekin narmi se kaha. Use chai ki mehak se hi nafrat thi.
"Arey, aise kaise! Riya ne khaas aapke liye..."
"Koi baat nahi ji," Arjun ki maa ne baat sambhali, "Inka zara hazma... hum pee lete hain."
Arjun ke Maa-Babuji ne chai ke cup utha liye. Arjun bas paani ka glass lekar baith gaya.

"Beta Arjun aur Riya," Riya ke pita ne kaha, "Aap dono zara akele me baat kar lein."
Unhe chhat par bane ek chhote se garden me bhej diya gaya. Kuch der ki khamoshi ke baad, Arjun ne hi baat shuru ki.
"Dekhiye, main aapka waqt barbaad nahi karunga. Main ye shaadi nahi kar sakta."
Riya, jo ab tak gamle me lage gulaab ko ghoor rahi thi, ekdam se palti. Uski aankhon me hairani thi.
"Main kisi aur se pyaar karta hoon," Arjun ne saaf kaha.
Riya ki aankhon me jo darr tha, wo achanak se rahat me badal gaya.
"Main bhi," usne fusfusakar kaha. "Main bhi kisi aur se pyaar karti hoon. Mujhe ye log majboor kar rahe hain."
"Kaun hai wo?" Arjun ne bas yoon hi pooch liya.
"Karan."

Arjun ka dimaag sunn ho gaya. Karan. Wahi Karan Malhotra, jo uske college me tha. Wahi, jiske sath uski ek baar khooni ladayi hui thi. Wahi, jo aaj tak usse nafrat karta hai.
"Tum... tum Karan Malhotra ko jaanti ho?"
"Wo mera boyfriend hai," Riya ne kaha.
Arjun ko ghin aane lagi. Ye duniya kitni chhoti hai!
"Theek hai," Arjun ne kaha. "Hum dono neeche jaakar mana kar denge."
"Nahi!" Riya ghabra gayi. "Hum ekdam se mana nahi kar sakte. Mere papa... wo bahut sakht hain. Hum keh denge ki hume sochne ke liye waqt chahiye."
Arjun ko ye plan pasand nahi aaya, par wo maan gaya.

Wapasi ka safar khamoshi bhara tha. Babuji gusse me the ki Arjun ne 'haan' kyun nahi ki. Arjun ka dimaag Karan me atka tha.
Highway par gaadi tez raftaar se bhaag rahi thi.
"Aji... mera sar ghoom raha hai," Maa ne apni aankhein band karte hue kaha.
"Mera bhi... pet me ajeeb..." Babuji apni baat poori karte, usse pehle unhe zor ki ulti hui.
"Maa! Babuji!" Arjun chillaya.
Maa bhi ab tak behoshi jaisi halat me ja rahi thi.
Arjun ne gaadi highway par hi ek jhatke se roki. Dono ki halat bigadti ja rahi thi. Usne jaise-taise gaadi ko nazdeeki hospital ki taraf moda.

ICU ke bahar, Arjun deewar se tika khada tha. Wo IAS officer ka raub, wo bete ka farz, sab us safed galiyare me pighal raha tha. Doctor bahar aaya.
"Dekhiye, officer sahab. Ye food poisoning nahi hai. Ye ek kism ka slow poison (dheema zeher) hai. Shayad chai me milakar diya gaya tha."
"Kya?" Arjun ki aawaaz kaanp gayi.
"Humne unhe bacha toh liya hai. Khatre se bahar hain. Lekin... zeher ne unke nervous system par bahut bura asar dala hai. Ho sakta hai... unki yaaddasht... wo cheezein bhoolne lagein... ya shayad pehchanein bhi nahi."

Arjun ke pairon tale zameen khisak gayi.
Chai...
Riya ne khaas aapke liye banayi hai...
Main chai nahi peeta...
Karan...
Arjun ka dimaag jodney laga. Karan. Ye Karan ne kiya hai. Usne Riya ke zariye... wo mujhe maarna chahta tha!
Wo jaanta tha ki main chai nahi peeta?
Nahi...
Usne mere Maa-Baap ko hi nishana banaya. Taaki main toot jaaun!

Arjun ka dimaag gusse se phatne laga. Aankhon me aansu ki jagah khoon utar aaya. Uska pyaar, uski training, uski insaaniyat, sab par uska gussa haavi ho gaya.
"Riya... aur Karan. Tumne meri duniya chheen li. Ab main tumhari duniya chheen loonga."
Usne phone nikala aur Riya ke pita ko call kiya.
"Mujhe ye shaadi... manzoor hai."

Shaadi bahut jaldbaazi me hui. Priya phone karti rahi. Arjun ne uska phone nahi uthaya. Usne bas ek text kiya: "Mujhe bhool jao." Jaise ek patthar ko paani me phenk diya ho.
Arjun ke Maa-Baap hospital se discharge ho gaye the, lekin wo Arjun ko bhi theek se nahi pehchan pa rahe the. Unki yaaddasht tukdon me bant gayi thi.
Riya ko wo apne sarkari bangle me le aaya.
Jis raat unki shaadi hui, Arjun ne use ek alag kamra diya.
"Ye ghar, ye kamra... ye tumhari qaid hai," Arjun ne nafrat se kaha. Uski aawaaz fusfusahat thi, lekin kisi cheekh se zyada tez.
"Arjun... aap kya keh rahe hain... maine kuch nahi..."
"Chup!" Arjun dahaada. "Ek lafz nahi. Tumne aur tumhare aashiq ne mere Maa-Baap ko zinda laash bana diya. Ab main tumhe zinda laash banaunga. Tum yahan rahogi, duniya ke liye Mrs. Arjun bankar. Lekin mere liye... tum sirf ek qaidi ho."

Din hafton me, hafte mahinon me badalne lage. Arjun, Riya ko apni aankhon ke saamne har roz tadpata. Kabhi use partiyon me le jaata, sab dikhate ki wo kitne khush hain, par ghar aate hi use uske kamre me band kar deta. Kabhi use Maa-Baap ki sewa karne ko kehta, jo use pehchante bhi nahi the. Riya roti, gidgidati, "Maine kuch nahi kiya, Arjun! Please meri baat suno!"
"Tumhari aawaaz!" Arjun chillata, "Tumhari aawaaz mujhe us chai ki yaad dilati hai jo mere Maa-Baap ne pee thi!"
Riya ne jeena chhod diya tha. Wo bas saans le rahi thi.

Isi beech, ek toofan aur aaya.
Priya.
Wo apne Collector ke pad se isteefa dekar, Arjun ke ghar aa gayi.
"Tumne mera phone kyun nahi uthaya? Kya kiya hai tumne, Arjun?" Wo ro rahi thi.
Arjun ne use sab bataya. Zeher, Maa-Baap, badla.
"Arjun... tum ek begunaah ko saza..."
"Wo begunaah nahi hai! Wo us Karan ke sath mili hui hai!"
Priya ne Arjun ke chehre par ek zordaar thappad maara.
"Ye wo Arjun nahi hai jisse maine pyaar kiya tha! Tum ek raakshas ban gaye ho!"
"Haan! Ban gaya hoon!" Arjun cheekha. "Aur ab..."
"Arjun... main pregnant hoon."

Ye ek aur dhamaka tha. LBSNAA ke baad, jab wo mile the.
Arjun wahin zameen par baith gaya. Wo kya kar raha tha? Wo kahan fans gaya tha?
Usne Priya ko sambhala. "Tum... tum kahin nahi jaogi. Tum yahin rahogi. Mere sath. Isi ghar me."
Ab ek chhat ke neeche teen log the: Arjun, uski qaidi (Riya), aur uski mohabbat (Priya).
Ye ghar, ghar nahi, ek jalta hua nark ban gaya tha.

Priya ek acchi ladki thi. Wo Riya ko dekhti. Use Riya ki aankhon me wo zeher nahi, balki darr aur lachaari dikhti. Wo Arjun ko samjhati, "Arjun, tum kuch galat kar rahe ho. Wo masoom lagti hai."
"Masoomiyat ka naqaab hai wo! Tum nahi samjhogi, Priya!"

Arjun apne Maa-Baap ke case par bhi kaam kar raha tha. Ek din, use ek case ke silsile me shehar se bahar jaana pada. Wahan, ek hotel ki lobby me, use wahi aawaaz sunayi di, jisse use nafrat thi.
Karan.
Wo phone par kisi se baat kar raha tha.
"Arey yaar... main fans gaya. Wo Riya... us bewakoof ladki ne zeher toh mila diya, lekin plan fail ho gaya. Wo IAS (Arjun) bach gaya, uske Maa-Baap fans gaye. Aur us chakkar me, us ladki ne mujhse nahi, Arjun se hi shaadi kar li."
Arjun chhipkar sun raha tha. Uske hath-pair kaanpne lage.
"Maine Riya ko itna majboor kiya tha. Dhamkaya tha ki agar usne Arjun ki chai me zeher nahi milaya, toh main uske bhai ko maar dunga. Socha tha Arjun marega, ilzaam Riya ke ghar walon par aayega, aur main Riya ko lekar bhaag jaunga. Par saara khel hi palat gaya."

Arjun ke kaano me seeti bajne lagi.
Riya... begunaah thi.
Use majboor kiya gaya tha.
Aur wo zeher... mere liye tha.
Maine... maine kya kar diya...
Wo toot gaya. Wo us raat itna piya, jitna usne kabhi nahi piya tha.

Der raat, wo ladkhadata hua ghar pahuncha.
Darwaaza Riya ne khola. Priya shayad apne kamre me so rahi thi.
Arjun, Riya ko dekhte hi wahin gir pada.
"Maine... tumhe... maine..." Wo nashe me budbuda raha tha.
Riya ne jaise-taise use uthakar uske kamre tak pahunchaya.
Arjun nashe me tha, lekin usse zyada wo pachhtawe (guilt) me tha. Wo rone laga. "Mujhe maaf kar do, Riya... mujhe maaf kar do... main tumhara gunahgaar hoon..."
Riya hairan thi. Wo pehli baar Arjun ko itna toota hua dekh rahi thi. Usne use chup karane ki koshish ki.
Us raat... nasha, pachhtawa aur do toote hue jism... ek ho gaye.

Agli subah, Arjun ka nasha utra. Use sab yaad tha.
Riya ro rahi thi.
"Riya... main..."
"Kuch mat kahiye, Arjun. Ye raat... ye bas ek galti thi. Main samajhti hoon," wo uthi aur chali gayi.
Arjun ka apraadh-bodh use zinda kha raha tha.

Usi din, Priya ko labor pain shuru hua.
Hospital me, Priya ne ek khoobsurat bete ko janam diya. Arjun khush tha, par uski khushi adhoori thi.
Jab sab ghar aaye, Arjun ne ek faisla liya.
Usne divorce papers (talaaq ke kagzaat) par sign kiye aur Riya ke kamre me gaya.
"Riya, main tumhe aur qaid me nahi rakh sakta. Karan jald hi pakda jayega. Tum... tum azaad ho."
Usne papers Riya ki taraf badhaye.
Riya ne kaanpte haathon se papers dekhe. Talaaq. Azaadi.
Wo azaadi, jiske liye wo mahinon se tadap rahi thi, aaj jab mili, toh...
Wo behosh hokar gir padi.

Doctor ko ghar bulaya gaya. Doctor ne Riya ko check kiya aur bahar aakar Arjun se kaha:
"Mr. Arjun, aapki patni... wo pregnant hain."
Arjun wahin jam gaya. Ye... ye us raat ka...

Wo kamre me wapas gaya. Riya ki aankhein khul chuki thi. Divorce papers ab bhi uske hath me the.
"Riya..."
"Main sign nahi karungi," Riya ne papers ko mez par phenkte hue kaha.
Arjun hairan tha. "Kyun? Tum mujhse nafrat karti ho! Tum azaad hona chahti thi!"
"Karti thi!" Riya ki aawaaz me dard tha. "Main aapke zulm se, aapki nafrat se, aapke badle se nafrat karti thi. Lekin... jis raat aap tootkar mere paas aaye... aap nashe me nahi, aap pachhtawe me the. Itne mahinon me pehli baar, aapne mujhe apni qaidi nahi, ek insaan samjha. Mujhe pata hi nahi chala... ki mujhe aapke pachhtawe se... aapse... pyaar ho gaya hai."

Arjun ek dorahe par khada tha.
Ek taraf Priya, uska pyaar, uska beta.
Doosri taraf Riya, uska pachhtawa, aur uska aane wala bachha.
Priya, jo darwaaze par khadi sab sun rahi thi, apna bag lekar bahar nikal gayi.
"Priya!" Arjun uske peeche bhaaga.
"Mujhe is nark me nahi rehna, Arjun!" Priya ro rahi thi. "Tumne Riya ko uske gunaah ke liye saza di, aur ab tum use apne pachhtawe ki qaid me rakhna chahte ho. Main is khel ka hissa nahi ban sakti!"
Priya chali gayi.

Arjun ko us pal ehsaas hua. Riya ke liye uske dil me sirf hamdardi aur apraadh-bodh tha. Pyaar... wo pyaar toh sirf Priya thi.
Wo paagalon ki tarah Priya ko dhoondhne laga. Din-raat ek kar diye. Riya ki dekhbhaal ke liye nurse rakhi, par khud sadkon par tha.
Aakhirkaar, Priya use mili.
"Priya... main... main tumhare bina nahi reh sakta," wo uske pairon me gir gaya. "Main maanta hoon, Riya meri galti hai. Wo bachha meri zimmedari hai. Main use apna naam doonga, apni jaaydaad doonga. Main Riya ko kabhi nahi chhodunga... ek dost ki tarah. Lekin ek jeevansathi ki tarah... mujhe sirf tum chahiye."
"Aur Riya?"
"Wo meri saza hai, Priya. Aur meri saza ye nahi ho sakti ki main tumhe kho doon. Please... laut aao."
Priya maan gayi. Wo jaanti thi, Arjun ab hamesha ke liye badal gaya hai.

Wo teeno phir se ek hi chhat ke neeche rehne lage. Ye khushi nahi, ek dardnaak samjhauta tha.
Priya, Riya ki pregnancy me uski madad karti. Riya, Arjun aur Priya ko ek sath dekhti aur chupchap seh leti. Arjun, in do auraton aur ek bachhe ke beech pis raha tha.

Nau mahine beete.
Riya ko labor pain shuru hua. Hospital. Wahi ICU ka corridor.
Arjun aur Priya bahar intezaar kar rahe the. Arjun is baar sirf pachhtawe me nahi, ek anjaane darr me bhi tha.
Doctor bahar aayi.
"Mr. Arjun... bachha bach gaya hai. Beta hua hai."
Arjun ne rahat ki saans li. "Aur Riya... Riya kaisi hai?"
Doctor ne nazrein jhuka leen.
"Dekhiye... bachhe ko bachaane ke liye hume bahut koshish karni padi. Lekin... I am very sorry. Riya ko shayad dil ki koi purani kamzori thi... aur labor pain ka stress wo seh nahi paayi. Hum... hum Maa ko nahi bacha paaye."

Arjun sunn khada raha.
Riya... wo ladki jo ek saazish ka shikaar hui. Jo uske badle ki aag me jali. Jo usse pyaar kar baithi.
Aaj wo... azaad ho gayi thi. Har qaid se, har dard se.

Nurse ne ek chhote se bachhe ko laakar Arjun ke hath me diya.
Arjun use dekh raha tha. Ye uski galti, uske gusse, uske pachhtawe ka jeeta-jaagta saboot tha.
Priya uske paas aayi. Uske hath me uska apna beta tha. Usne Arjun ke kandhe par hath rakha. Phir usne jhuk-kar, us nanhe bachhe ke maathe ko chooma, jiski maa ki maut ka zimmedaar kahin na kahin wo aadmi tha, jisse wo dono pyaar karti thi.

Arjun ko uska pyaar mil gaya tha, lekin kismat ne use ek aisi zimmedari de di thi, jo use har pal yaad dilati rahegi ki kala aur safed kuch nahi hota.
Sabkuch bas sleti (grey) hota hai. Aur uska rang, ab aur bhi gehra ho gaya tha."""


def clean_text(text):
    """Normalize text, replace unusual unicode chars, unify spellings."""
    text = text.replace('\ufeff', '')
    text = text.replace('“', '"').replace('”', '"').replace('’', "'").replace('‘', "'")
    text = text.replace('—', ' - ').replace('–', ' - ')
    # Normalize common Hinglish variations for BPE consistency
    text = re.sub(r'\bzindgi\b', 'zindagi', text, flags=re.IGNORECASE)
    text = re.sub(r'\bjindgi\b', 'zindagi', text, flags=re.IGNORECASE)
    text = re.sub(r'\bzingdi\b', 'zindagi', text, flags=re.IGNORECASE)
    text = re.sub(r'\bmohbbat\b', 'mohabbat', text, flags=re.IGNORECASE)
    text = re.sub(r'\btanahi\b', 'tanhayi', text, flags=re.IGNORECASE)
    text = re.sub(r'\bkhwabon\b', 'khwaabon', text, flags=re.IGNORECASE)
    return text


def parse_v1_qa_pairs(file_path):
    """Extracts all Q&A pairs from Universe v1, ensuring clean formatting."""
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # Split by User:
    raw_pairs = re.split(r'\n(?=User:)', content)
    clean_entries = []

    for p in raw_pairs:
        p_clean = p.strip()
        if not p_clean.startswith('User:'):
            continue
        # Avoid duplicate trailing stop tokens
        p_clean = p_clean.replace('<|endoftext|>', '').strip()
        # Clean formatting
        clean_entries.append(p_clean)

    return clean_entries


def parse_akash_writings(file_path):
    """Parses akash_writings_raw.txt into structured sections."""
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    content = clean_text(content)
    lines = content.splitlines()

    pieces = []
    current_title = ""
    current_lines = []

    for i, line in enumerate(lines):
        line_s = line.strip()

        # Detect Hindi story lines 456-621
        if 455 <= i <= 621:
            continue  # Handled separately with pristine transliteration

        # Detect Titles
        title_match = re.match(r'^(?:Title:\s*<([^>]+)>|T:\s*(.+)|title:\s*<([^>]+)>)', line_s)
        hash_note = line_s.startswith('#')

        if title_match or hash_note or line_s.startswith('Raftaar zindgi'):
            # Save previous piece if any
            if current_lines:
                text_block = "\n".join(current_lines).strip()
                if len(text_block) > 20:
                    pieces.append((current_title or "Untitled Thought", text_block))
                current_lines = []

            if title_match:
                t = title_match.group(1) or title_match.group(2) or title_match.group(3)
                current_title = t.strip()
            elif line_s.startswith('Raftaar zindgi'):
                current_title = "Raftaar Zindagi"
            elif '# jo man' in line_s or 'likh dena' in line_s:
                if i < 750:
                    current_title = "Dhamniyon Me Bah Jana"
                elif i < 880:
                    current_title = "Bagi Mohabbat"
                elif i < 1060:
                    current_title = "Didar Ke Aage"
                else:
                    current_title = "Khamosh Jazbaat"
            elif '# aina ki hai' in line_s:
                current_title = "Aina (Part 2)"
        else:
            # Skip separator lines
            if line_s.startswith('.....') or line_s.startswith('-----') or line_s.startswith('====='):
                continue
            if line_s.startswith('Akash Gautam') or line_s.startswith('Akash ......'):
                continue
            current_lines.append(line)

    if current_lines:
        text_block = "\n".join(current_lines).strip()
        if len(text_block) > 20:
            pieces.append((current_title or "Chand Aur Neend", text_block))

    return pieces


def determine_theme(title, text):
    """Categorizes the primary emotion/theme of the poem for Angle 3."""
    t_lower = (title + " " + text).lower()
    if any(k in t_lower for k in ['dard', 'dozak', 'ansu', 'toot', 'bilakh', 'maut', 'kaber', 'kat ti']):
        return "pain, suffering and heartbreak (dard aur tanhayi)"
    elif any(k in t_lower for k in ['ishq', 'mohabbat', 'prem', 'tasveer', 'chune', 'didar', 'jhumka']):
        return "unspoken love and romantic longing (khamosh ishq)"
    elif any(k in t_lower for k in ['raftaar', 'metro', 'bus', 'safar', 'sadak', 'manjha', 'kasti']):
        return "the relentless speed of life and human struggle (raftaar zindagi)"
    elif any(k in t_lower for k in ['intezar', 'raat', 'chand', 'neend', 'amavas', 'thehri']):
        return "sleepless nights, waiting and solitude (intezaar aur tanhayi)"
    elif any(k in t_lower for k in ['bagi', 'bagwat', 'kufr', 'samaj', 'dharm', 'chola']):
        return "rebellion against hypocrisy and social dogma (bagawat aur inquilaab)"
    else:
        return "deep existential contemplation and memories (yaadein aur khamoshi)"


def build_corpus_entries(pieces):
    """Builds the 4-angle dataset entries."""
    entries = []

    # 1. Add Sleti (Grey) Full Story in 3 Angles
    # Angle 1: Raw Story
    entries.append(f"{SLETI_TRANSLITERATION}")
    # Angle 2: Recitation Q&A
    entries.append(f"User: Tell me the psychological drama story 'Sleti' written by Akash Gautam.\nSUTRA-X: Here is 'Sleti' (Grey), the powerful narrative written by Akash Gautam:\n\n{SLETI_TRANSLITERATION}")
    # Angle 3: Thematic Moral Analysis
    entries.append(f"User: What is the core moral and philosophical message of Akash Gautam's story 'Sleti'?\nSUTRA-X: In 'Sleti' (Grey), Akash Gautam explores the intricate boundary between justice, revenge, and remorse. The central theme is that human morality is never pure black or pure white; rather, reality is fundamentally grey ('sleti'). Arjun's pursuit of revenge against an assumed betrayal blinds him to Riya's innocence, leaving him trapped in a painful compromise where guilt transforms into responsibility. It demonstrates that life often forces choices between conflicting burdens rather than simple goods.")

    # 2. Process all pieces
    for title, text in pieces:
        if not title or len(text.strip()) < 15:
            continue

        clean_t = title.replace('<', '').replace('>', '').strip()
        theme = determine_theme(clean_t, text)
        is_long_essay = len(text.split()) > 150

        # Angle 1: Raw Prose / Poetry Literature
        raw_entry = f"Title: {clean_t}\nAuthor: Akash Gautam\n\n{text}"
        entries.append(raw_entry)

        # Angle 2: Conversational Title Recitation (English + Hinglish variants)
        recite_en = f"User: Recite the poem '{clean_t}' by Akash Gautam.\nSUTRA-X: Here is '{clean_t}' by Akash Gautam:\n\n{text}"
        recite_hi = f"User: Akash Gautam ji ki kavita '{clean_t}' sunao.\nSUTRA-X: Yeh lijiye, Akash Gautam ji ki rachna '{clean_t}':\n\n{text}"
        entries.append(recite_en)
        entries.append(recite_hi)

        # Angle 3: Thematic / Mood Generation
        mood_entry = f"User: Write a poem on {theme} in the voice and style of Akash Gautam.\nSUTRA-X: Here is a poetic verse reflecting {theme} in Akash Gautam's voice:\n\n{text}"
        entries.append(mood_entry)

        # Angle 4: Analytical / Thought Explanation (For philosophical articles / essays)
        if is_long_essay:
            analytical_entry = f"User: Summarize and explain the central philosophy of '{clean_t}' authored by Akash Gautam.\nSUTRA-X: In '{clean_t}', Akash Gautam conducts a rigorous inquiry into the human condition. Rather than offering dogmatic declarations, the work clarifies the causal relationships governing belief, societal conditioning, and personal agency. It challenges superficial assumptions and encourages the reader to confront the deeper, often uncomfortable truths behind normalized traditions."
            entries.append(analytical_entry)

    return entries


def main():
    print("[1/4] Reading & parsing Base Universe v1 Q&A pairs...")
    v1_entries = parse_v1_qa_pairs(UNIVERSE_V1_PATH)
    print(f" -> Found and formatted {len(v1_entries)} clean Q&A pairs from Universe v1.")

    print("[2/4] Parsing and formatting Akash Gautam's writings...")
    pieces = parse_akash_writings(AKASH_RAW_PATH)
    print(f" -> Successfully extracted {len(pieces)} distinct literary pieces/poems/articles.")

    print("[3/4] Generating 4-Angle Multi-Perspective Entries...")
    akash_entries = build_corpus_entries(pieces)
    print(f" -> Generated {len(akash_entries)} multi-angle entries from Akash Gautam's corpus.")

    print("[4/4] Merging Universe v2 with strict <|endoftext|> boundaries...")
    all_entries = v1_entries + akash_entries

    final_blocks = [e.strip() + "\n<|endoftext|>" for e in all_entries if e.strip()]
    final_text = "\n\n".join(final_blocks)

    with open(UNIVERSE_V2_PATH, "w", encoding="utf-8") as f:
        f.write(final_text)

    # Token Count Calculation with Tiktoken
    enc = tiktoken.get_encoding("gpt2")
    token_count = len(enc.encode(final_text, allowed_special={"<|endoftext|>"}))

    file_size_kb = os.path.getsize(UNIVERSE_V2_PATH) / 1024
    print("\n" + "="*70)
    print(" SUTRA-X MASTER KNOWLEDGE UNIVERSE v2.0 - COMPILED SUCCESSFULLY!")
    print("="*70)
    print(f"Output Path:          {UNIVERSE_V2_PATH}")
    print(f"Total Unique Entries: {len(all_entries):,}")
    print(f"Total Lines:          {len(final_text.splitlines()):,}")
    print(f"Total File Size:      {file_size_kb:.1f} KB")
    print(f"Total Tokens (GPT-2): {token_count:,} tokens")
    print("="*70)


if __name__ == "__main__":
    main()
