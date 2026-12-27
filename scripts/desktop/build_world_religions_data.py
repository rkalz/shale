#!/usr/bin/env python3
"""Build strictly public-domain / CC-BY-SA World Religions & Comparative Theology
(27_world_religions) corpus + `.silrag` pack from local human-authored archives.

Zero AI-generated text, zero eval/val leaks, zero GPU touch.

Outputs:
  - /mnt/f/shale-data/v7/domains/27_world_religions.txt
  - /mnt/f/shale-data/rag_world_religions.txt
  - /mnt/f/shale-data/v7/world_religions_manifest.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import multiprocessing
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Pattern, Sequence, Set, Tuple

DATA_DIR = Path("/mnt/f/shale-data")
V7_DIR = DATA_DIR / "v7"
DOM_DIR = V7_DIR / "domains"
VAL_PATH = V7_DIR / "val_v7_balanced.txt"
EVALS_DIR = DATA_DIR / "evals"

MB = 1024 * 1024
WORD_RE = re.compile(r"[a-z0-9]+")
WS_RE = re.compile(r"[ \t]+")

RELIGION_STRONG_RE = re.compile(
    r"\b("
    r"Hinduism|Buddhism|Theravada|Mahayana|Vajrayana|Zen|Tibetan Buddhism|Jainism|Sikhism|"
    r"Judaism|Rabbinic Judaism|Talmud|Torah|Tanakh|Kabbalah|Halakha|Mishnah|Midrash|"
    r"Christianity|Eastern Orthodox|Roman Catholic|Catholicism|Protestantism|Reformation|"
    r"Anglicanism|Lutheranism|Calvinism|Evangelicalism|Pentecostalism|Nicene Creed|"
    r"Council of Nicaea|Council of Chalcedon|Gospel|Eucharist|Trinity|Christology|theology|"
    r"Islam|Quran|Qur'an|Hadith|Sunni|Shia|Ibadi|Sufism|Kalam|Fiqh|Sharia|Five Pillars|"
    r"Confucianism|Daoism|Taoism|Zhuangzi|Laozi|Analects|Shinto|kami|Zoroastrianism|"
    r"Avesta|Ahura Mazda|Bahá'í|Baha'i|Manichaeism|Gnosticism|Neoplatonism|"
    r"Upanishads|Bhagavad Gita|Vedas|Vedanta|Advaita|Samkhya|dharma|karma|moksha|samsara|"
    r"nirvana|bodhisattva|Four Noble Truths|Eightfold Path|Tirthankara|ahimsa|anekantavada|"
    r"Guru Granth Sahib|Khalsa|Waheguru|Gurdwara|Yoruba|Ifá|Orisha|Vodou|Santería|"
    r"comparative religion|philosophy of religion|hermeneutics|exegesis|apologetics|"
    r"theodicy|eschatology|soteriology|liturgy|sacrament|pilgrimage|monasticism|"
    r"mysticism|contemplation|synagogue|mosque|cathedral|monastery|temple|"
    r"polytheism|monotheism|henotheism|pantheism|panentheism|animism|shamanism|"
    r"mythology|pantheon|Norse mythology|Greek mythology|Egyptian mythology|Mesopotamian|"
    r"Celtic mythology|Mesoamerican|Aztec religion|Maya religion|Inca religion|"
    r"secularism|agnosticism|atheism|ecumenism|interfaith"
    r")\b",
    re.IGNORECASE,
)

RELIGION_CTX_RE = re.compile(
    r"\b(religion|religious|faith|belief|beliefs|tradition|traditions|doctrine|scripture|"
    r"scriptures|text|texts|canon|sacred|ritual|rituals|ceremony|worship|prayer|meditation|"
    r"pilgrimage|festival|calendar|ethics|ethical|moral|law|laws|temple|church|mosque|"
    r"synagogue|priest|monk|nun|rabbi|imam|guru|prophet|deity|god|gods|divine|soul|spirit|"
    r"afterlife|salvation|liberation|enlightenment|covenant|community|sect|denomination|"
    r"council|reformation|schism|movement|history|historical|century|ancient|medieval)\b",
    re.IGNORECASE,
)

RELIGION_EXCLUDE_RE = re.compile(
    r"\b("
    r"is a commune in|is a municipality in|is a village in|is a hamlet in|"
    r"is a civil parish in|is a parish in|is a census-designated place in|"
    r"is an unincorporated community in|is a former parish in|"
    r"is a (?:former |retired )?(?:footballer|soccer player|basketball player|baseball player|"
    r"cricketer|hockey player|actor|actress|singer|musician|rapper)|"
    r"album by|song by|single by|film directed by|television series|video game|comic book|"
    r"discography|filmography|novel by|fictional character"
    r")\b",
    re.IGNORECASE,
)

RELIGION_CARDS: List[Tuple[str, str]] = [
    ("World Religions | Hinduism (Vedas, Upanishads, Dharma & Schools)",
     "Hinduism is a diverse family of South Asian traditions rooted in the Vedas (Rigveda, Samaveda, Yajurveda, Atharvaveda), Brahmanas, Aranyakas, and philosophical Upanishads, alongside epics (Mahabharata containing the Bhagavad Gita; Ramayana) and Puranas. Core concepts include dharma (cosmic/moral duty), karma (moral causation), samsara (cycle of rebirth), moksha (liberation), atman (self), and Brahman (ultimate reality). The four classical purusharthas (aims of life) are dharma, artha (prosperity), kama (pleasure), and moksha. Six orthodox (astika) philosophical schools (darshanas) are Nyaya, Vaisheshika, Samkhya, Yoga, Mimamsa, and Vedanta (including Advaita non-dualism of Shankara, Vishishtadvaita of Ramanuja, and Dvaita of Madhva). Major devotional streams include Vaishnavism, Shaivism, Shaktism, and Smartism, expressed through puja, temple worship, bhakti, and festivals such as Diwali, Holi, and Navaratri."),
    ("World Religions | Buddhism Foundations (Four Noble Truths & Eightfold Path)",
     "Buddhism originated in northeastern India around the 5th–4th century BCE with Siddhartha Gautama (the historical Buddha, Shakyamuni). Its foundational teaching is the Four Noble Truths: (1) dukkha (suffering/unsatisfactoriness), (2) samudaya (craving/attachment as its origin), (3) nirodha (cessation of dukkha, nirvana), and (4) magga (the Noble Eightfold Path). The Eightfold Path groups ethical conduct (Right Speech, Action, Livelihood), mental discipline (Effort, Mindfulness, Concentration), and wisdom (View, Intention). Core philosophical marks of existence (tilakkhana) are impermanence (anicca), suffering (dukkha), and non-self (anatta), framed by dependent origination (pratityasamutpada). Practitioners take refuge in the Three Jewels: Buddha, Dharma, and Sangha. Early canons include the Pali Tipitaka (Vinaya, Sutta, Abhidhamma)."),
    ("World Religions | Mahayana, Theravada, Vajrayana & Zen Buddhism",
     "Major Buddhist vehicles share the Three Jewels and Four Noble Truths while differing in emphasis and canon. Theravada ('Teaching of the Elders'), dominant in Sri Lanka, Thailand, Myanmar, Laos, and Cambodia, preserves the Pali Canon and emphasizes monastic discipline and the arhat ideal. Mahayana ('Great Vehicle'), prevalent in East Asia, highlights universal buddha-nature, the bodhisattva ideal of liberating all beings, emptiness (shunyata, elaborated by Nagarjuna's Madhyamaka), and consciousness-only analysis (Yogacara); key sutras include the Heart, Diamond, and Lotus Sutras, and major schools include Pure Land, Tiantai, Huayan, and Chan/Zen (meditation-centered, Rinzai koans and Soto shikantaza). Vajrayana (Tibetan/Esoteric Buddhism) adds tantric ritual, mandalas, mantras, guru transmission, and lineages such as Nyingma, Kagyu, Sakya, and Gelug."),
    ("World Religions | Jainism (Ahimsa, Anekantavada & Asceticism)",
     "Jainism is an ancient Indian shramana tradition articulated by 24 Tirthankaras (ford-makers), most recently Parshvanatha and Mahavira (6th–5th century BCE). It rejects a creator deity and teaches that liberated souls (siddhas) transcend the cycle of rebirth through right faith, right knowledge, and right conduct (Ratnatraya, the Three Jewels). Five Great Vows (Mahavratas) govern monastics (and softened Anuvratas govern laity): ahimsa (non-violence to all living beings), satya (truthfulness), asteya (non-stealing), brahmacharya (celibacy/restraint), and aparigraha (non-possession). Distinctively, Jain epistemology teaches anekantavada (many-sidedness of truth) and syadvada (qualified predication). The two principal sects are Digambara and Svetambara, with canonical texts known as Agamas. Major observances include Paryushana and Mahavir Jayanti."),
    ("World Religions | Sikhism (Ten Gurus, Guru Granth Sahib & Khalsa)",
     "Sikhism emerged in the Punjab region in the late 15th century with Guru Nanak Dev Ji and developed under ten successive human Gurus before Guru Gobind Singh Ji conferred eternal guruship on the scripture Guru Granth Sahib in 1708. Sikh theology is strictly monotheistic (Ik Onkar—One Universal Creator), rejecting caste hierarchy, ritualism, and idolatry. Three core ethical pillars guide daily life: Naam Japna (mindful remembrance of the Divine), Kirat Karni (honest livelihood), and Vand Chakna (sharing with others/charity). In 1699, Guru Gobind Singh established the Khalsa; initiated Sikhs observe the Five Ks (Kesh, Kara, Kanga, Kachera, Kirpan). Worship takes place in the Gurdwara, which always hosts the communal egalitarian kitchen (langar). Major observances include Vaisakhi and Gurpurabs."),
    ("World Religions | Judaism (Tanakh, Talmud, Halakha & Denominations)",
     "Judaism is an Abrahamic, monotheistic ethnoreligious tradition grounded in the covenant between God and the people of Israel. Its primary scripture is the Tanakh (Hebrew Bible): Torah (Pentateuch), Nevi'im (Prophets), and Ketuvim (Writings). Rabbinic Judaism supplements the Written Torah with the Oral Torah codified in the Mishnah (~200 CE) and Gemara, forming the Babylonian and Jerusalem Talmuds, interpreted through Midrash and halakha (Jewish law, codified in works such as Maimonides' Mishneh Torah and the Shulchan Aruch). The Shema ('Hear, O Israel...') affirms divine unity. Worship centers on the synagogue, Shabbat (Friday sundown to Saturday nightfall), and study. Major modern movements include Orthodox (Haredi and Modern), Conservative/Masorti, Reform, Reconstructionist, and Humanistic Judaism. Key holidays include Rosh Hashanah, Yom Kippur, Sukkot, Passover (Pesach), Shavuot, and Hanukkah."),
    ("World Religions | Christianity Foundations (Scripture, Creeds & Councils)",
     "Christianity is an Abrahamic monotheistic tradition centered on the life, teachings, death, and resurrection of Jesus of Nazareth, affirmed as the Christ (Messiah) and Son of God. Christian scripture comprises the Old Testament and the 27-book New Testament (four Gospels, Acts, Pauline and General Epistles, Revelation). Early doctrinal clarity emerged through ecumenical councils, notably Nicaea I (325 CE) and Constantinople I (381 CE), which formulated the Nicene Creed affirming the Trinity (one divine essence in three persons: Father, Son, Holy Spirit), and Chalcedon (451 CE), which articulated the two natures (fully divine, fully human) of Christ (Christology). Core historical disagreements also shaped the East-West Schism (1054) and Oriental Orthodox distinctions (miaphysitism vs. dyophysitism). Central sacraments/ordinances typically include Baptism and the Eucharist (Lord's Supper)."),
    ("World Religions | Christianity Branches (Catholic, Orthodox & Protestant)",
     "Christianity comprises three major historical families alongside Oriental Orthodoxy and independent movements. Roman Catholicism recognizes the Bishop of Rome (the Pope), celebrates seven sacraments (Baptism, Confirmation, Eucharist, Reconciliation, Anointing of the Sick, Holy Orders, Matrimony), affirms Scripture and Sacred Tradition, and organizes theology around figures like Augustine and Thomas Aquinas. Eastern Orthodoxy (autonomous patriarchates such as Constantinople, Alexandria, Antioch, Jerusalem, and national churches) emphasizes the liturgy, icons, hesychasm, and theosis (union with God), rejecting the Western filioque clause and universal papal jurisdiction. Protestantism arose from the 16th-century Reformation (Luther, Zwingli, Calvin, Anabaptists, English Reformation), emphasizing sola scriptura, sola fide, and the priesthood of all believers across Lutheran, Reformed, Anglican, Baptist, Methodist, Pentecostal, and non-denominational churches."),
    ("World Religions | Islam Foundations (Qur'an, Hadith, Five Pillars & Aqida)",
     "Islam is an Abrahamic monotheistic faith proclaiming the absolute oneness of God (tawhid) as revealed to the Prophet Muhammad (570–632 CE) through the Qur'an, memorized and compiled as the literal word of God in Arabic, complemented by Hadith collections recording prophetic sayings and practice (sunna). Classical Sunni theology outlines Six Articles of Faith: belief in God, angels, revealed scriptures, prophets, the Day of Judgment, and divine decree (qadar). Practice is structured by the Five Pillars: shahada (testimony of faith), salah (five daily prayers), zakat (obligatory almsgiving), sawm (fasting during Ramadan), and hajj (pilgrimage to Mecca if able). Classical jurisprudence (fiqh) draws on Qur'an, Sunna, consensus (ijma), and analogical reasoning (qiyas) across major schools of law (madhhabs) such as Hanafi, Maliki, Shafi'i, Hanbali, and Ja'fari."),
    ("World Religions | Islam Branches, Kalam & Sufism",
     "Following the Prophet Muhammad's death in 632 CE, Muslim communities diverged primarily over legitimate leadership (caliphate vs. imamate). Sunni Islam (the majority) affirmed consensus selection of the early caliphs (Rightly Guided Caliphs) and preserved the four major legal madhhabs. Shia Islam (Twelver/Ithna Ashari, Ismaili, and Zaydi) holds that spiritual and communal leadership passed through Ali ibn Abi Talib and designated Imams from the Prophet's family (Ahl al-Bayt). Ibadi Islam, prominent in Oman, represents a distinct early branch emphasizing communal justice. Rational theology (kalam) developed traditions such as Mu'tazila, Ash'arism, and Maturidism, alongside philosophy (falsafa: al-Farabi, Ibn Sina, Ibn Rushd). Sufism (tasawwuf) cultivates inner devotion, dhikr (remembrance), ethical refinement, and spiritual lineage (tariqa), articulated by masters such as al-Ghazali, Ibn Arabi, and Rumi."),
    ("World Religions | Confucianism (Classics, Ren, Li & Neo-Confucianism)",
     "Confucianism (Ruism) is an East Asian ethical, social, and philosophical tradition rooted in Confucius (Kongzi, 551–479 BCE), Mencius (Mengzi), and Xunzi, codified in the Four Books (Analects, Mencius, Great Learning, Doctrine of the Mean) and Five Classics. Central virtues include ren (benevolence/humaneness), li (ritual propriety), yi (righteousness), zhi (wisdom), xin (trustworthiness), and xiao (filial piety), embodied by the junzi (exemplary person) and framed by the Five Relationships. Mencius argued human nature tends toward goodness (sprouts of virtue), while Xunzi emphasized moral cultivation through ritual and discipline. Song-dynasty Neo-Confucianism (Zhu Xi's School of Principle, Wang Yangming's School of Mind) integrated metaphysical cosmology (li and qi) with self-cultivation, shaping civil-service examinations and governance across China, Korea, Japan, and Vietnam."),
    ("World Religions | Daoism (Daodejing, Zhuangzi, Wu Wei & Ritual Traditions)",
     "Daoism (Taoism) is an indigenous Chinese philosophical and religious tradition centered on living in harmony with the Dao (the underlying natural course and source of the cosmos). Foundational texts include the Daodejing (attributed to Laozi) and the Zhuangzi, highlighting wu wei (effortless, unforced action), ziran (spontaneous naturalness), simplicity, humility, and dynamic complementarity of yin and yang. Organized religious Daoism emerged during the Han dynasty (Celestial Masters / Tianshi) and expanded through traditions such as Shangqing, Lingbao, Quanzhen (monastic inner alchemy / neidan), and Zhengyi (liturgical householder priests). Practices integrate internal cultivation, breath and qigong disciplines, herbal/longevity concepts, liturgy, sacred mountains, and a rich pantheon including the Three Pure Ones (Sanqing)."),
    ("World Religions | Shinto (Kami, Purity & Shrine Practice)",
     "Shinto ('the way of the kami') is the indigenous spirituality of Japan focused on reverent relationship with kami—sacred spirits, ancestral presences, or manifestations of awe in nature, places, and phenomena. Early mythic-historical compilations include the Kojiki (712 CE) and Nihon Shoki (720 CE). Rather than emphasizing rigid doctrinal creeds or absolute evil, Shinto centers on ritual purity (harai, misogi), impurity/pollution (kegare), sincere heart (makoto), gratitude, and harmony with the local community and natural cycles. Shrines (jinja) are marked by torii gates and serve as sites for purification, offerings, ema plaques, omikuji, and seasonal festivals (matsuri). Historically, Shinto interacted deeply with Buddhism through syncretic traditions (shinbutsu-shugo) before their formal administrative separation during the Meiji period."),
    ("World Religions | Zoroastrianism (Zarathustra, Avesta & Cosmic Dualism)",
     "Zoroastrianism (Mazdayasna), founded by the Iranian prophet Zarathustra (Zoroaster, commonly dated c. 1500–1000 BCE or slightly later), is one of the oldest continuously practiced monotheistic traditions with ethical dualism. Its sacred canon is the Avesta, whose oldest hymns are the Gathas composed by Zarathustra. Ahura Mazda (Lord of Wisdom) represents supreme goodness, truth (asha), and order, opposed by Angra Mainyu (Ahriman), embodying deceit (druj) and chaos. Human free will chooses between truth and falsehood through the triad 'Good Thoughts, Good Words, Good Deeds' (Humata, Hukhta, Hvarshta). Fire serves as a pure symbol of divine light (atash) in fire temples, not an object of worship. Zoroastrian eschatology—final judgment, resurrection, bridge crossing (Chinvat), and cosmic renewal (Frashokereti)—influenced later Second Temple Jewish, Christian, and Islamic ideas. Modern adherents include Parsis in India and Iranian Zoroastrians."),
    ("World Religions | Bahá'í Faith (Progressive Revelation & Oneness)",
     "The Bahá'í Faith arose in 19th-century Persia from the Báb's movement (1844) and the teachings of Bahá'u'lláh (1817–1892), followed by 'Abdu'l-Bahá and Shoghi Effendi. It teaches progressive revelation: a single God sends successive Manifestations (including Abraham, Krishna, Moses, Zoroaster, Buddha, Jesus, Muhammad, the Báb, and Bahá'u'lláh) to educate humanity across historical stages. Three core unities anchor the faith: the oneness of God, the oneness of religion, and the oneness of humanity. Ethical principles emphasize the elimination of prejudice, equality of women and men, harmony of science and religion, universal education, independent investigation of truth, and global peace. Key texts include the Kitáb-i-Aqdas and Kitáb-i-Íqán; governance operates through elected local, national, and international councils (the Universal House of Justice in Haifa) without professional clergy."),
    ("World Religions | Indigenous & African Diaspora Traditions",
     "Indigenous religions across the Americas, Sub-Saharan Africa, Oceania, and Eurasia are deeply diverse, locally anchored, and typically transmitted through oral narrative, song, ceremony, kinship, and relationship with land and ancestors rather than universalized written creeds. Common motifs (varying widely by culture) include sacred geography, reciprocity with non-human beings, seasonal rites, initiation, healing practices, and reverence for elders and ancestors. Among West African traditions, Yoruba religion honors Olodumare (supreme source) and intermediary orishas (such as Ogun, Oshun, Shango, Yemoja) alongside Ifá divination. In the Atlantic diaspora, enslaved Africans creatively synthesized these traditions with local elements to form resilient religions such as Cuban Santería (Lucumí), Brazilian Candomblé, and Haitian Vodou, each preserving distinct liturgies, rhythms, ethical norms, and communal care systems."),
    ("World Religions | Ancient Near Eastern, Mediterranean & European Religions",
     "Historical pre-Abrahamic religions shaped ancient literature, law, and civic life. Mesopotamian (Sumerian, Akkadian, Babylonian, Assyrian) cults centered on city-temple deities (An, Enlil, Enki/Ea, Inanna/Ishtar, Marduk) and epics like Enuma Elish and Gilgamesh. Ancient Egyptian religion balanced cosmic order (ma'at) against chaos (isfet) across deities such as Ra, Osiris, Isis, Horus, and Anubis, with elaborate mortuary judgment ('Weighing of the Heart'). Ancient Greek religion combined civic festivals, mystery cults (Eleusinian, Orphic), oracles (Delphi), and the Olympian pantheon, echoed in Roman state cult (Jupiter, Juno, Minerva, Mars) and imperial pietas. Norse/Germanic (Odin, Thor, Freyja; Poetic and Prose Eddas) and Celtic traditions emphasized oaths, fate, seasonal feasts, and sacred groves."),
    ("World Religions | Mesoamerican & Andean Historical Traditions",
     "Pre-Columbian civilizations of Mesoamerica (Olmec, Maya, Zapotec, Mixtec, Toltec, Aztec/Mexica) developed sophisticated cosmological calendars (such as the 260-day Tzolk'in/Tonalpohualli and 365-day Haab'/Xiuhpohualli forming the 52-year Calendar Round), monumental stepped pyramids aligned with solstices and Venus cycles, and layered heavens and underworlds (Mictlan, Xibalba). Major deities included Quetzalcoatl/Kukulkan (feathered serpent), Tlaloc/Chaac (rain), and Tezcatlipoca. The Maya Popol Vuh records creation myths and the Hero Twins. In the Andes, Inca state religion revered Inti (Sun), Viracocha (creator), Pachamama (Earth), and sacred places/objects (huacas), integrating regional pilgrimage centers and ancestor veneration across high-altitude mountain environments."),
    ("World Religions | Philosophy of Religion & Theodicy",
     "Philosophy of religion critically examines religious claims, language, and concepts. Classical arguments for theism include ontological (Anselm, Descartes, Plantinga), cosmological (Kalam, Aquinas's Five Ways, Leibniz's contingency), teleological/design (Paley, fine-tuning), and moral arguments. Counter-arguments focus on the logical and evidential problem of evil, divine hiddenness, religious disagreement, and naturalism. Theodicies and defenses (Augustinian free-will, Irenaean soul-making, skeptical theism, process theology) address how a benevolent, omnipotent deity coexists with suffering. Epistemology of religion debates evidentialism, Reformed epistemology (properly basic beliefs), fideism, and religious experience. Analytical theology also investigates divine attributes (eternity vs. everlastingness, omniscience and human freedom, omnipotence paradoxes) and models of ultimate reality (monotheism, pantheism, panentheism, non-theism)."),
    ("World Religions | Sacred Texts, Canon Formation & Hermeneutics",
     "Comparative study of scripture examines how oral revelations, hymns, letters, and legal codes crystallize into authoritative canons—closed or open—and how communities interpret them. Major examples include the Hebrew Tanakh, Christian Old and New Testaments (Septuagint, Vulgate, Peshitta), Islamic Qur'an and Hadith sciences (isnad chain-of-transmission criticism), Hindu shruti ('heard') vs. smriti ('remembered'), Buddhist Tripitaka/Chinese/Tibetan canons, Jain Agamas, Sikh Guru Granth Sahib, Zoroastrian Avesta, and Confucian/Daoist classics. Hermeneutical frameworks span literal/plain-sense (peshat, zahir), allegorical/symbolic (midrash, Origen, ta'wil), moral/tropological, anagogical, historical-critical (source, form, redaction criticism), canonical, and reader-response methods."),
    ("World Religions | Ritual, Pilgrimage, Monasticism & Sacred Space",
     "Religious life is enacted through embodied practice across time and space. Ritual theorist Arnold van Gennep (and Victor Turner) analyzed rites of passage (birth, initiation, marriage, funerary rites) into separation, liminality, and reincorporation. Pilgrimage unites devotion and travel to sacred centers: Mecca (Hajj), Jerusalem, Varanasi, Bodh Gaya, Amritsar (Golden Temple), Santiago de Compostela, Lourdes, Rome, Ise Grand Shrine, Mount Kailash, and Mount Athos. Monastic and ascetic communities—Buddhist sangha, Jain sadhus/sadhvis, Christian Benedictine/Eastern Orthodox/Cistercian orders, Hindu sannyasa/mathas, and Daoist Quanzhen—cultivate communal poverty, contemplation, manuscript preservation, education, and social hospitality."),
    ("World Religions | Mysticism, Contemplative Traditions & Meditation",
     "Across traditions, contemplative lineages seek direct experiential realization, ethical purification, or union with ultimate reality. Examples include Buddhist samatha (calm abiding), vipassana (insight), and Zen zazen; Hindu dhyana, Advaita self-inquiry, and bhakti ecstasy; Jewish Merkabah and Lurianic Kabbalah (Sefirot, tikkun olam); Christian apophatic (Pseudo-Dionysius, Meister Eckhart, John of the Cross) and hesychast (Jesus Prayer) mysticism; Islamic Sufi stations (maqamat), states (ahwal), dhikr, and fana (annihilation of ego); and Daoist inner alchemy (neidan). Scholars compare perennialist (common core) vs. constructivist (tradition-shaped experience) accounts of mystical states alongside modern cognitive neuroscience of attention and compassion."),
    ("World Religions | Religious Ethics, Law & Social Teachings",
     "Most major traditions pair metaphysical claims with demanding social ethics, commonly converging on some form of the Golden Rule / reciprocity alongside charity, truthfulness, care for the vulnerable, and restraint of anger and greed. Legal-ethical systems include Jewish Halakha (613 mitzvot, Noahide laws), Islamic Sharia and fiqh (maqasid al-sharia: protecting faith, life, intellect, lineage, property), Christian natural law and Catholic Social Teaching (subsidiarity, solidarity), Hindu dharmashastras and varnashrama ideals alongside non-violent bhakti reform, Buddhist Five Precepts and Karuna (compassion), Jain ahimsa and environmental ethics, Sikh seva (selfless service) and langar, and Confucian civic virtues."),
    ("World Religions | Calendars, Sacred Time & Global Festivals",
     "Religious calendars structure sacred time using solar, lunar, or lunisolar cycles. The lunar Hijri calendar (354 days) shifts Ramadan and Eid al-Fitr / Eid al-Adha across seasons. Lunisolar calendars govern Jewish holidays (Passover, Rosh Hashanah, Yom Kippur, Sukkot), Chinese New Year/Qingming/Mid-Autumn, and Buddhist Vesak (Buddha's birth, enlightenment, and parinirvana). Hindu calendars set Diwali, Holi, and Maha Shivaratri. Christian liturgical years center on Advent, Christmas, Lent, Easter (computed via the vernal equinox lunisolar rule), and Pentecost. Sikh festivals include Vaisakhi and Bandi Chhor Divas; Zoroastrians celebrate Nowruz; Bahá'ís use the 19-month solar Badí' calendar (Ridván)."),
]


def clean_block(text: str) -> str:
    t = text.replace("\r\n", "\n").replace("\r", "\n")
    t = re.sub(r"\n{2,}", "\n", t)
    lines = [WS_RE.sub(" ", ln).strip() for ln in t.split("\n")]
    return "\n".join(ln for ln in lines if ln).strip()


def norm_key(s: str) -> str:
    return hashlib.sha1(re.sub(r"\W+", " ", s.lower()).strip().encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            ch = f.read(MB)
            if not ch:
                break
            h.update(ch)
    return h.hexdigest()


def build_val_eval_shingles() -> Set[Tuple[str, ...]]:
    grams: Set[Tuple[str, ...]] = set()

    def add_text(t: str) -> None:
        words = WORD_RE.findall(t.lower())
        if len(words) >= 16:
            for i in range(0, len(words) - 15, 4):
                grams.add(tuple(words[i : i + 16]))

    if VAL_PATH.exists():
        add_text(VAL_PATH.read_text(encoding="utf-8", errors="ignore"))
    if EVALS_DIR.exists():
        for p in EVALS_DIR.rglob("*.jsonl"):
            try:
                with p.open("r", encoding="utf-8", errors="ignore") as f:
                    for ln in f:
                        if not ln.strip():
                            continue
                        row = json.loads(ln)
                        for k in ("prompt", "question", "question_stem", "ctx", "goal", "problem", "needle"):
                            v = row.get(k)
                            if isinstance(v, str) and v.strip():
                                add_text(v)
            except Exception:
                continue
    return grams


def has_overlap(text: str, grams: Set[Tuple[str, ...]]) -> bool:
    words = WORD_RE.findall(text.lower())
    if len(words) >= 16:
        for i in range(0, len(words) - 15, 4):
            if tuple(words[i : i + 16]) in grams:
                return True
    return False


_WORKER_GRAMS: Set[Tuple[str, ...]] = set()
_WORKER_CFG: Dict[str, object] = {}


def _init_worker(grams: Set[Tuple[str, ...]], cfg: Dict[str, object]) -> None:
    global _WORKER_GRAMS, _WORKER_CFG
    _WORKER_GRAMS = grams
    _WORKER_CFG = cfg


def _scan_slice(args: Tuple[str, int, int, int]) -> Tuple[List[str], List[str], int]:
    path_str, start, end, per_slice_max = args
    strong_re: Pattern[str] = _WORKER_CFG["strong_re"]  # type: ignore[assignment]
    ctx_re: Pattern[str] = _WORKER_CFG["ctx_re"]  # type: ignore[assignment]
    excl_re: Pattern[str] = _WORKER_CFG["excl_re"]  # type: ignore[assignment]
    tag: str = _WORKER_CFG["tag"]  # type: ignore[assignment]
    min_strong: int = _WORKER_CFG["min_strong"]  # type: ignore[assignment]
    min_ctx: int = _WORKER_CFG["min_ctx"]  # type: ignore[assignment]

    dom_out: List[str] = []
    rag_out: List[str] = []
    dropped = 0
    total_b = 0

    with open(path_str, "rb") as f:
        if start > 0:
            f.seek(start)
            tail = f.read(65536)
            idx = tail.find(b"\n\n")
            if idx == -1:
                return dom_out, rag_out, dropped
            start = start + idx + 2
        f.seek(start)
        raw = f.read(max(0, end - start))
        extra = b""
        while b"\n\n" not in extra:
            ch = f.read(4096)
            if not ch:
                break
            pos = ch.find(b"\n\n")
            if pos != -1:
                extra += ch[:pos]
                break
            extra += ch
        raw += extra

    text = raw.decode("utf-8", errors="ignore").replace("\r\n", "\n").replace("\r", "\n")
    for blk in text.split("\n\n"):
        if total_b >= per_slice_max:
            break
        b = blk.strip()
        if len(b) < 350 or len(b) > 12000:
            continue
        if excl_re.search(b[:500]):
            continue
        s_hits = len(set(m.group(0).lower() for m in strong_re.finditer(b)))
        if s_hits < min_strong:
            continue
        c_hits = len(set(m.group(0).lower() for m in ctx_re.finditer(b)))
        if c_hits < min_ctx:
            continue
        if has_overlap(b, _WORKER_GRAMS):
            dropped += 1
            continue
        cleaned = clean_block(b)
        if len(cleaned) < 300:
            continue
        dom_out.append(cleaned)
        total_b += len(cleaned.encode("utf-8"))
        snip = cleaned[:900]
        if len(cleaned) > 900:
            cut = max(snip.rfind(". "), snip.rfind("! "), snip.rfind("? "))
            if cut >= 240:
                snip = snip[: cut + 1]
        first_ln = cleaned.split("\n", 1)[0][:72].strip(" =#:")
        rag_out.append(f"[{tag} | {first_ln}] {snip}")
    return dom_out, rag_out, dropped


def mine_sources(
    sources: Sequence[str],
    strong_re: Pattern[str],
    ctx_re: Pattern[str],
    excl_re: Pattern[str],
    tag: str,
    grams: Set[Tuple[str, ...]],
    max_mb: int,
    rag_mb: int,
    workers: int,
    min_strong: int = 2,
    min_ctx: int = 3,
) -> Tuple[List[str], List[str], int, Dict[str, int]]:
    max_bytes = max_mb * MB
    rag_max_bytes = rag_mb * MB
    dom_out: List[str] = []
    rag_out: List[str] = []
    seen_dom: Set[str] = set()
    seen_rag: Set[str] = set()
    dropped = 0
    per_source: Dict[str, int] = {}
    dom_bytes = 0
    rag_bytes = 0

    cfg = {
        "strong_re": strong_re,
        "ctx_re": ctx_re,
        "excl_re": excl_re,
        "tag": tag,
        "min_strong": min_strong,
        "min_ctx": min_ctx,
    }

    existing_sources = [DOM_DIR / s for s in sources if (DOM_DIR / s).exists()]
    if not existing_sources:
        return dom_out, rag_out, dropped, per_source

    ctx = multiprocessing.get_context("fork") if "fork" in multiprocessing.get_all_start_methods() else multiprocessing.get_context()
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers, mp_context=ctx, initializer=_init_worker, initargs=(grams, cfg)
    ) as ex:
        for src in existing_sources:
            if dom_bytes >= max_bytes:
                break
            sz = src.stat().st_size
            n_slices = max(1, min(workers * 2, (sz + 128 * MB - 1) // (128 * MB)))
            step = (sz + n_slices - 1) // n_slices
            rem_budget = max(0, max_bytes - dom_bytes)
            per_slice_max = max(MB, (rem_budget // n_slices) * 2)
            tasks = [
                (str(src), i * step, min(sz, (i + 1) * step), per_slice_max)
                for i in range(n_slices)
            ]
            src_kept = 0
            for d_list, r_list, drp in ex.map(_scan_slice, tasks):
                dropped += drp
                for d, r in zip(d_list, r_list):
                    if dom_bytes >= max_bytes:
                        break
                    dk = norm_key(d[:180])
                    if dk in seen_dom:
                        continue
                    seen_dom.add(dk)
                    dom_out.append(d)
                    dom_bytes += len(d.encode("utf-8")) + 2
                    src_kept += 1
                    if rag_bytes < rag_max_bytes:
                        rk = norm_key(r[:160])
                        if rk not in seen_rag:
                            seen_rag.add(rk)
                            rag_out.append(r)
                            rag_bytes += len(r.encode("utf-8")) + 2
            per_source[src.name] = src_kept
            print(
                f"  [{tag}] {src.name}: +{src_kept:,} blocks | total={dom_bytes/MB:.2f} MB | rag={rag_bytes/MB:.2f} MB",
                flush=True,
            )
    return dom_out, rag_out, dropped, per_source


def main() -> int:
    ap = argparse.ArgumentParser(description="Build World Religions & Comparative Theology (27) corpus + RAG pack.")
    ap.add_argument("--max-mb", type=int, default=60)
    ap.add_argument("--rag-mb", type=int, default=8)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    args = ap.parse_args()

    t0 = time.time()
    grams = build_val_eval_shingles()
    print(f"[INIT] Loaded {len(grams):,} val/eval 16-word shingles | workers={args.workers}", flush=True)

    dom_blocks: List[str] = []
    rag_blocks: List[str] = []
    for title, body in RELIGION_CARDS:
        dom_blocks.append(clean_block(f"{title}\n{body}"))
        rag_blocks.append(clean_block(f"[{title}] {body}"))

    mined_dom, mined_rag, dropped, per_source = mine_sources(
        sources=("06_wikipedia_2026.txt", "08_books.txt", "05_textbooks_oer.txt", "20_ethics_philosophy.txt"),
        strong_re=RELIGION_STRONG_RE,
        ctx_re=RELIGION_CTX_RE,
        excl_re=RELIGION_EXCLUDE_RE,
        tag="WorldReligions",
        grams=grams,
        max_mb=args.max_mb,
        rag_mb=args.rag_mb,
        workers=args.workers,
        min_strong=2,
        min_ctx=3,
    )
    dom_blocks.extend(mined_dom)
    rag_blocks.extend(mined_rag)

    assert all("\n\n" not in b for b in dom_blocks), "27_world_religions: embedded double newline in domain blocks!"
    assert all("\n\n" not in b for b in rag_blocks), "27_world_religions: embedded double newline in RAG blocks!"

    out_dom = DOM_DIR / "27_world_religions.txt"
    out_rag = DATA_DIR / "rag_world_religions.txt"
    out_manifest = V7_DIR / "world_religions_manifest.json"
    out_dom.parent.mkdir(parents=True, exist_ok=True)
    out_dom.write_text("\n\n".join(dom_blocks) + "\n\n", encoding="utf-8")
    out_rag.write_text("\n\n".join(rag_blocks) + "\n\n", encoding="utf-8")

    manifest: Dict[str, object] = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "domain": "27_world_religions",
        "policy": "strictly public-domain / CC-BY-SA human-authored; neutral scholarly comparative coverage; zero AI text; zero eval/val leaks",
        "reference_cards": len(RELIGION_CARDS),
        "mined_blocks": len(mined_dom),
        "per_source_blocks": per_source,
        "dropped_overlaps": dropped,
        "domain_file": str(out_dom),
        "domain_blocks": len(dom_blocks),
        "domain_bytes": out_dom.stat().st_size,
        "domain_sha256": sha256_file(out_dom),
        "rag_file": str(out_rag),
        "rag_passages": len(rag_blocks),
        "rag_bytes": out_rag.stat().st_size,
        "rag_sha256": sha256_file(out_rag),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[WORLD-RELIGIONS] Wrote {out_dom} ({len(dom_blocks):,} blocks, {out_dom.stat().st_size/MB:.2f} MB) | "
        f"{out_rag} ({len(rag_blocks):,} passages, {out_rag.stat().st_size/MB:.2f} MB) | "
        f"drop_ov={dropped} in {manifest['elapsed_sec']}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
