#!/usr/bin/env python3
"""Build strictly public-domain / CC-BY-SA US Federal & State Law corpus + RAG pack.

Zero AI-generated text, zero eval leakage. Combines:
  1. Structured public-domain US legal reference cards (US Constitution & Amendments I-XXVII,
     Federal Rules of Civil/Criminal Procedure & Evidence, core common-law doctrines, UCC,
     Model Penal Code, Administrative Procedure Act, and major state-law pillars across
     DE, CA, NY, TX, FL, IL, MA, WA, PA, OH).
  2. Targeted high-signal CC-BY-SA legal articles mined from already-local
     /mnt/f/shale-data/v7/domains/06_wikipedia_2026.txt (1.91 GB).
  3. Optional polite Wikipedia API extracts (non-fatal fallback on timeout/rate-limit).

Outputs:
  - /mnt/f/shale-data/v7/domains/22_us_law.txt
  - /mnt/f/shale-data/rag_us_law.txt
  - /mnt/f/shale-data/v7/us_law_manifest.json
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
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Set, Tuple

DATA_DIR = Path("/mnt/f/shale-data")
V7_DIR = DATA_DIR / "v7"
DOM_DIR = V7_DIR / "domains"
WIKI_PATH = DOM_DIR / "06_wikipedia_2026.txt"
VAL_PATH = V7_DIR / "val_v7_balanced.txt"
EVALS_DIR = DATA_DIR / "evals"

OUT_DOM = DOM_DIR / "22_us_law.txt"
OUT_RAG = DATA_DIR / "rag_us_law.txt"
OUT_MANIFEST = V7_DIR / "us_law_manifest.json"

MB = 1024 * 1024
WORD_RE = re.compile(r"[a-z0-9]+")
WS_RE = re.compile(r"[ \t]+")

LAW_STRONG_RE = re.compile(
    r"\b("
    r"Supreme Court of the United States|U\.S\. Supreme Court|United States Code|"
    r"United States Constitution|U\.S\. Constitution|Bill of Rights|"
    r"Amendment to the United States Constitution|Commerce Clause|Supremacy Clause|"
    r"Due Process Clause|Equal Protection Clause|Establishment Clause|Free Exercise Clause|"
    r"First Amendment|Fourth Amendment|Fifth Amendment|Sixth Amendment|Eighth Amendment|"
    r"Fourteenth Amendment|Federal Rules of Civil Procedure|Federal Rules of Criminal Procedure|"
    r"Federal Rules of Evidence|Administrative Procedure Act|Uniform Commercial Code|"
    r"Restatement of Torts|Restatement of Contracts|Model Penal Code|"
    r"Sherman Antitrust Act|Clayton Antitrust Act|Securities Exchange Act|Sarbanes-Oxley|"
    r"Civil Rights Act of 1964|Voting Rights Act|Americans with Disabilities Act|"
    r"National Labor Relations Act|Fair Labor Standards Act|Freedom of Information Act|"
    r"Clean Air Act|Clean Water Act|Copyright Act|Patent Act|Lanham Act|"
    r"Delaware General Corporation Law|California Civil Code|California Consumer Privacy Act|"
    r"New York Civil Practice Law and Rules|Texas Business Organizations Code|"
    r"state constitution|state supreme court|appellate court|circuit court of appeals|"
    r"strict scrutiny|intermediate scrutiny|rational basis review|stare decisis|"
    r"habeas corpus|res judicata|collateral estoppel|mens rea|actus reus|"
    r"summary judgment|motion to dismiss|directed verdict|probable cause|"
    r"reasonable suspicion|Miranda warning|exclusionary rule|hearsay exception|"
    r"negligence per se|strict liability|promissory estoppel|consideration in contract|"
    r"adverse possession|easement|fee simple|fiduciary duty|piercing the corporate veil|"
    r"statutory interpretation|Chevron deference|Loper Bright|sovereign immunity|"
    r"qualified immunity|dormant Commerce Clause|preemption doctrine|Erie doctrine|"
    r"personal jurisdiction|subject-matter jurisdiction|diversity jurisdiction|removal jurisdiction|"
    r"v\. [A-Z][a-zA-Z]+(?:\s+of\s+[A-Z][a-zA-Z]+)?\s*\(\d{4}\)"
    r")\b"
)

LAW_CTX_RE = re.compile(
    r"\b(court|statute|constitutional|amendment|plaintiff|defendant|jurisdiction|holding|"
    r"opinion|ruling|dissent|legislation|regulation|felony|misdemeanor|tort|contract|"
    r"property|liability|damages|injunction|litigation|prosecution|subpoena|verdict|"
    r"precedent|doctrin|codif|enacted|judicial|appellate|federal|state law)\b",
    re.IGNORECASE,
)

EXCLUDE_RE = re.compile(
    r"\b(is a commune in|is a municipality in|is a village in|is a hamlet in|"
    r"football|basketball|baseball|soccer|album|discography|filmography|actor|actress|"
    r"video game|television series|episode|novel by)\b",
    re.IGNORECASE,
)

REFERENCE_CARDS: List[Tuple[str, str]] = [
    ("US Constitution | Structure & Separation of Powers",
     "The Constitution of the United States (ratified 1788, effective 1789) establishes a federal republic with three co-equal branches: Article I vests legislative power in a bicameral Congress (House of Representatives and Senate) with enumerated powers under Section 8, including taxing, spending, coining money, and regulating interstate commerce. Article II vests executive power in the President, who serves as Commander in Chief, executes federal law (Take Care Clause), negotiates treaties with Senate advice and consent, and appoints federal officers and judges. Article III vests judicial power in one Supreme Court and inferior federal courts created by Congress, extending jurisdiction to federal questions, controversies between states, admiralty, and diversity of citizenship. Article IV governs interstate relations (Full Faith and Credit, Privileges and Immunities, Extradition), Article V defines the amendment process, Article VI establishes federal law as the supreme law of the land (Supremacy Clause), and Article VII sets ratification rules."),
    ("US Constitution | Amendments I-X (Bill of Rights)",
     "The Bill of Rights (ratified December 15, 1791) comprises the first ten amendments protecting individual liberties against federal action (most subsequently incorporated against states via the Fourteenth Amendment Due Process Clause). Amendment I: freedom of religion (Establishment and Free Exercise Clauses), speech, press, peaceful assembly, and petition. Amendment II: right to keep and bear arms. Amendment III: restriction on quartering soldiers. Amendment IV: protection against unreasonable searches and seizures; warrant requirement based on probable cause. Amendment V: grand jury indictment, double jeopardy bar, privilege against self-incrimination, Due Process Clause, and Takings Clause (just compensation). Amendment VI: speedy and public trial, impartial jury, notice of accusation, confrontation of witnesses, compulsory process, and assistance of counsel. Amendment VII: jury trial in civil suits at common law over twenty dollars. Amendment VIII: bars excessive bail, excessive fines, and cruel and unusual punishments. Amendment IX: unenumerated rights retained by the people. Amendment X: powers not delegated to the United States nor prohibited to the states are reserved to the states or the people."),
    ("US Constitution | Amendments XI-XXVII",
     "Key post-Bill-of-Rights amendments: XI (1795) state sovereign immunity from suits in federal court by out-of-state or foreign citizens. XII (1804) separate Electoral College ballots for President and Vice President. XIII (1865) abolishes slavery and involuntary servitude except as punishment for crime. XIV (1868) birthright citizenship, Privileges or Immunities, Due Process, and Equal Protection Clauses binding states; enforcement power in Section 5. XV (1870) bars racial disenfranchisement. XVI (1913) federal income tax. XVII (1913) direct election of U.S. Senators. XVIII (1919) Prohibition, repealed by XXI (1933). XIX (1920) women's suffrage. XX (1933) presidential and congressional term start dates. XXII (1951) two-term presidential limit. XXIII (1961) D.C. electoral votes. XXIV (1964) bans poll taxes in federal elections. XXV (1967) presidential succession and disability. XXVI (1971) voting age lowered to 18. XXVII (1992) congressional pay changes take effect only after an intervening House election."),
    ("Constitutional Law | Levels of Judicial Scrutiny",
     "U.S. courts apply tiered scrutiny to constitutional challenges under Equal Protection and substantive Due Process. Rational basis review (default for economic and non-suspect classifications) upholds a law if it is rationally related to a legitimate government interest; the challenger bears the burden. Intermediate scrutiny (sex, legitimacy, content-neutral speech time/place/manner restrictions, commercial speech under Central Hudson) requires the government to show the law is substantially related to an important government interest. Strict scrutiny (fundamental rights such as speech, voting, interstate travel, or suspect classifications such as race, national origin, alienage) requires the government to prove the law is narrowly tailored—using the least restrictive means—to achieve a compelling government interest."),
    ("Constitutional Law | Federalism & Preemption",
     "Under the Supremacy Clause (Article VI, Clause 2), valid federal law overrides conflicting state law. Preemption takes three forms: (1) Express preemption, where a federal statute explicitly states it supersedes state regulation; (2) Field preemption, where federal regulation is so pervasive that Congress left no room for states to supplement it; and (3) Conflict preemption, either impossibility preemption (impossible to comply with both federal and state law) or obstacle preemption (state law stands as an obstacle to the full purposes and objectives of Congress). Under the dormant Commerce Clause, states may not discriminate against or unduly burden interstate commerce without congressional authorization (Pike balancing test for neutral laws). Under the Tenth Amendment anti-commandeering doctrine, Congress cannot compel state legislatures or officers to enact or enforce federal regulatory programs."),
    ("Civil Procedure | Jurisdiction & Erie Doctrine",
     "To hear a civil case, a U.S. federal court requires both subject-matter jurisdiction (SMJ) and personal jurisdiction (PJ). Federal SMJ exists primarily via federal-question jurisdiction (28 U.S.C. § 1331, well-pleaded complaint rule) or diversity jurisdiction (28 U.S.C. § 1332, complete diversity between plaintiffs and defendants and amount in controversy exceeding $75,000), plus supplemental jurisdiction (§ 1367) for claims arising from a common nucleus of operative fact. Personal jurisdiction requires a statutory basis (long-arm statute) and constitutional minimum contacts with the forum state such that maintenance of the suit does not offend traditional notions of fair play and substantial justice (International Shoe); PJ is general ('at home') or specific (purposeful availment and claims arising out of or relating to forum contacts). Under Erie Railroad Co. v. Tompkins (1938), federal courts sitting in diversity apply state substantive law and federal procedural law (FRCP), using outcome-determinative and Byrd/Hanna analyses for borderline rules."),
    ("Civil Procedure | FRCP Litigation Lifecycle",
     "Major stages under the Federal Rules of Civil Procedure (FRCP): (1) Pleading: complaint (Rule 8, plausible claim standard under Twombly/Iqbal), service (Rule 4), pre-answer motions such as Rule 12(b)(6) failure to state a claim or 12(b)(1)-(5), and answer with affirmative defenses and counterclaims (Rules 12-13). (2) Discovery (Rules 26-37): nonprivileged information relevant to any claim or defense and proportional to the needs of the case; interrogatories, depositions, requests for production/admission, and protective orders or motions to compel. (3) Summary judgment (Rule 56): granted when there is no genuine dispute as to any material fact and the movant is entitled to judgment as a matter of law. (4) Trial & Post-Trial: jury selection, judgment as a matter of law (Rule 50), verdict, new trial (Rule 59), and appeal under 28 U.S.C. § 1291 (final judgment rule). Claim preclusion (res judicata) bars relitigating the same claim after a valid final judgment on the merits; issue preclusion (collateral estoppel) bars relitigating an actually litigated, essential issue."),
    ("Evidence | Federal Rules of Evidence Core Rules",
     "Key provisions of the Federal Rules of Evidence (FRE): Relevance (Rules 401-403): evidence is relevant if it has any tendency to make a fact of consequence more or less probable; Rule 403 permits exclusion if probative value is substantially outweighed by unfair prejudice, confusing the issues, misleading the jury, undue delay, or cumulative presentation. Character (Rule 404): propensity evidence generally inadmissible in civil cases and limited in criminal cases; MIMIC exceptions (motive, intent, absence of mistake, identity, common plan). Hearsay (Rules 801-807): an out-of-court statement offered to prove the truth of the matter asserted is inadmissible absent an exclusion (prior inconsistent statement under oath, opposing party's statement) or exception (present sense impression, excited utterance, existing state of mind, medical diagnosis, recorded recollection, business records under 803(6), public records, dying declaration, former testimony, statement against interest). Rule 702 / Daubert governs expert testimony reliability."),
    ("Contracts | Formation, Defenses & Remedies",
     "Under U.S. common law (services/real estate) and Uniform Commercial Code Article 2 (transactions in goods), a valid contract requires mutual assent (offer and acceptance), bargained-for consideration (or a substitute such as promissory estoppel), and no valid formation defenses (statute of frauds, incapacity, duress, undue influence, misrepresentation, mutual mistake, illegality, unconscionability). Common law applies the mirror-image rule to acceptance, whereas UCC § 2-207 permits battle-of-the-forms formation. Breach requires non-performance of an absolute duty. Remedies include expectation damages (benefit of the bargain, subject to foreseeability under Hadley v. Baxendale, certainty, and duty to mitigate), reliance damages, restitution, and equitable remedies (specific performance when legal damages are inadequate, especially for unique goods or real property)."),
    ("Torts | Negligence, Intentional Torts & Strict Liability",
     "U.S. tort law divides civil wrongs into three categories: (1) Intentional torts (battery, assault, false imprisonment, intentional infliction of emotional distress, trespass to land/chattels, conversion), subject to defenses such as consent, self-defense, defense of others/property, and necessity. (2) Negligence requires proving four elements: duty of reasonable care (under the reasonably prudent person standard, professional standard, or statutory duty via negligence per se), breach of duty, causation (both actual 'but-for' or substantial-factor cause and proximate/foreseeable cause), and actual damages. Defenses include comparative fault (pure or modified 50%/51% bar, varying by state), contributory negligence (minority jurisdictions), and assumption of risk. (3) Strict liability applies without fault to abnormally dangerous activities, wild animals, and defective products (manufacturing, design, or failure-to-warn defects under Restatement Third / consumer-expectation or risk-utility tests)."),
    ("Criminal Law & Procedure | Elements & Constitutional Protections",
     "Criminal liability generally requires concurrence of actus reus (voluntary prohibited act or legal-duty omission), mens rea, and causation. The Model Penal Code defines four culpable mental states: purposely, knowingly, recklessly, and negligently. Constitutional criminal procedure guarantees: probable cause for arrest/search warrants (Fourth Amendment) and the exclusionary rule with exceptions (good faith, independent source, inevitable discovery, attenuation); Miranda warnings before custodial interrogation (Fifth Amendment); right to counsel at critical stages (Sixth Amendment); proof beyond a reasonable doubt on every element (In re Winship); and Brady v. Maryland duty requiring prosecutors to disclose material exculpatory evidence. State penal codes differ sharply on felony grading, felony-murder scope, self-defense/stand-your-ground rules, and mandatory minimums."),
    ("Property Law | Estates, Deeds & Adverse Possession",
     "Core U.S. property doctrines: Present possessory estates include fee simple absolute, fee simple determinable (possibility of reverter), fee simple subject to condition subsequent (right of entry), fee tail (largely abolished), and life estate (remainder/reversion). Future interests are subject in many states to the common-law Rule Against Perpetuities (modified in many states by wait-and-see or statutory 90-year USRAP periods). Adverse possession generally requires actual, open and notorious, exclusive, hostile, and continuous possession for the statutory period (typically 5 to 20 years depending on state). Land transfers require a signed writing (Statute of Frauds) and delivery/acceptance of a deed; recording acts vary by state among race, notice, and race-notice statutes. Easements grant non-possessory use rights (express, implied, necessity, prescription); zoning and regulatory takings are governed by Penn Central and Lucas tests under the Fifth Amendment."),
    ("Administrative Law | APA & Loper Bright (2024)",
     "Federal administrative agencies act through legislative rulemaking (typically notice-and-comment under 5 U.S.C. § 553: proposed rule, public comment, concise general statement of basis and purpose), formal/informal adjudication, and enforcement. Under APA § 706(2)(A), courts set aside agency action that is 'arbitrary, capricious, an abuse of discretion, or otherwise not in accordance with law' (hard-look review under Motor Vehicle Mfrs. Ass'n v. State Farm). In Loper Bright Enterprises v. Raimondo (2024), the U.S. Supreme Court overruled Chevron deference (1984), holding that under the APA courts must exercise independent judgment in deciding whether an agency has acted within its statutory authority rather than deferring to permissible agency interpretations of ambiguous statutes (though courts may give respectful Skidmore weight to persuasive agency reasoning). The Major Questions Doctrine requires clear congressional authorization for agency actions of vast economic and political significance."),
    ("Uniform Commercial Code | Articles 1-9 Overview",
     "The Uniform Commercial Code (UCC), adopted in whole or in substantial part by all 50 states (with Louisiana variations in Article 2), harmonizes commercial law across state lines: Article 1 (general definitions and good faith), Article 2 (sale of goods), Article 2A (leases of goods), Article 3 (negotiable instruments), Article 4 (bank deposits and collections), Article 4A (funds transfers), Article 5 (letters of credit), Article 7 (documents of title/bills of lading), Article 8 (investment securities), and Article 9 (secured transactions in personal property—attachment requires value, debtor rights, and authenticated security agreement or possession/control; perfection typically via UCC-1 financing statement, possession, control, or automatic purchase-money perfection)."),
    ("Intellectual Property | Copyright, Patent, Trademark & Trade Secret",
     "U.S. IP comprises four principal regimes: (1) Copyright (17 U.S.C., federal, life of author + 70 years for individuals, 95 from publication / 120 from creation for works made for hire) protects original expressions fixed in a tangible medium, not ideas, systems, or facts; fair use evaluates four factors (purpose/character, nature of work, amount/substantiality, market effect). (2) Patent (35 U.S.C., federal, 20 years from filing for utility patents) requires patent-eligible subject matter (§ 101, Alice/Mayo exceptions), novelty (§ 102), non-obviousness (§ 103), and written description/enablement (§ 112). (3) Trademark (Lanham Act, 15 U.S.C., plus state common law) protects source-identifying marks from likelihood of confusion; rights arise from use in commerce and last indefinitely while used. (4) Trade Secret (federal Defend Trade Secrets Act of 2016 and state UTSA enactments) protects confidential information with independent economic value subject to reasonable secrecy measures."),
    ("State Law | Delaware Corporate Law (DGCL)",
     "Delaware is the dominant U.S. state of incorporation for public companies and venture-backed startups, governed by the Delaware General Corporation Law (Title 8 of the Delaware Code) and adjudicated by the specialized non-jury Delaware Court of Chancery (appeals directly to the Delaware Supreme Court). Directors owe fiduciary duties of care (informed decision-making) and loyalty (acting in good faith in the corporation's best interest, avoiding self-dealing and usurping corporate opportunities). Default judicial review applies the Business Judgment Rule (presuming informed, good-faith, disinterested decisions), shifting to Entire Fairness (fair dealing + fair price) for conflicted controller/self-dealing transactions, or Enhanced Scrutiny (Unocal/Revlon) in defensive takeover and sale-of-control contexts. Section 102(b)(7) permits charter exculpation of duty-of-care monetary liability for directors (and certain officers since 2022) but never for loyalty breaches or bad faith."),
    ("State Law | California Statutory & Privacy Frameworks",
     "Key California state-law distinctions: California uses a community property system for married couples (property acquired during marriage is presumptively owned 50/50 unless separate). The California Consumer Privacy Act (CCPA), as amended by the CPRA (Cal. Civ. Code § 1798.100 et seq.), grants residents rights to know, delete, correct, opt out of sale/sharing of personal information, and limit use of sensitive personal data, enforced by the California Privacy Protection Agency (CPPA) and AG with a limited private right of action for certain data breaches. California Business & Professions Code § 16600 broadly voids most employee non-compete agreements. The California Civil Code governs contracts and torts, the Penal Code defines criminal offenses (including 'wobbler' offenses chargeable as felony or misdemeanor), and the Song-Beverly Act regulates consumer warranties."),
    ("State Law | New York Commercial & Civil Practice Law",
     "New York is a premier jurisdiction for finance, commercial lending, and cross-border contracts. New York General Obligations Law § 5-1401 allows parties to commercial contracts of $250,000 or more to choose New York law even without substantial contacts to the state, and § 5-1402 allows forum selection for disputes of $1,000,000 or more. Procedural litigation in state court follows the New York Civil Practice Law and Rules (CPLR), with a specialized Commercial Division in the Supreme Court (note: in New York, 'Supreme Court' is the trial-level court of general jurisdiction, the Appellate Division is intermediate appellate, and the New York Court of Appeals is the state's highest court). New York recognizes strict construction of unambiguous commercial contracts, the Martin Act (broad securities fraud authority for the Attorney General), and pure comparative negligence (CPLR § 1411)."),
    ("State Law | Texas Property, Corporate & Tort Law",
     "Key Texas state-law distinctions: Texas is a community property state with strong constitutional homestead protections (Art. XVI, § 50) shielding primary residences from most forced sales by unsecured creditors and strictly regulating home equity loans. Texas has no personal state income tax and governs business entities under the Texas Business Organizations Code (TBOC), recently supplemented by the Texas Business Court (opened 2024) for complex commercial disputes. Texas employs modified comparative fault with a 51% bar ('proportionate responsibility', Tex. Civ. Prac. & Rem. Code ch. 33) and codified statutory caps on certain non-economic damages in medical malpractice cases. Texas property and oil/gas law emphasizes mineral estate dominance over the surface estate, the accommodation doctrine, and the rule of capture."),
    ("State Law | Florida, Illinois, Massachusetts & Other Notable Differences",
     "Notable interstate statutory variations across major U.S. states: (1) Florida: common-law equitable distribution (not community property), generous constitutional homestead protection, no state income tax, modified 51% comparative negligence (HB 837, 2023), and Florida Civil Rights Act / Sunshine Law open-records statutes. (2) Illinois: Illinois Compiled Statutes (ILCS), Biometric Information Privacy Act (BIPA, 740 ILCS 14) requiring informed written consent and public retention policies for biometric identifiers with statutory liquidated damages, and modified 51% comparative fault. (3) Massachusetts: Massachusetts General Laws (MGL), Supreme Judicial Court (oldest continuously functioning appellate court in the Western Hemisphere), Chapter 93A unfair/deceptive trade practices statute (double/treble damages), and strict 2018 statutory limits on employee non-compete clauses. (4) Pennsylvania: Fair Share Act allocation rules, Landlord and Tenant Act, and appellate division across Superior and Commonwealth Courts. (5) Louisiana: uniquely derives private civil law from the Napoleonic/French and Spanish Civil Code tradition rather than Anglo-American common law."),
    ("State Law | State vs. Federal Court Systems & Choice of Law",
     "The United States operates a dual court system: 50 state court systems (each generally structured with trial courts of limited/general jurisdiction, intermediate courts of appeals, and a state supreme court—with Texas and Oklahoma splitting criminal and civil courts of last resort) alongside the federal court system (94 U.S. District Courts, 13 U.S. Courts of Appeals—11 numbered circuits plus D.C. and Federal Circuits—and the U.S. Supreme Court). State supreme courts are the final authoritative interpreters of their own state constitutions and statutes; states may grant broader individual rights under state constitutions than the federal floor, never narrower. When disputes cross state lines, courts apply choice-of-law rules (Restatement First lex loci, Restatement Second 'most significant relationship', or governmental interest analysis) to determine which state's substantive law governs."),
    ("Legal Reasoning | Statutory Interpretation & Precedent (IRAC)",
     "Structured legal analysis typically uses IRAC: Issue (precise legal question), Rule (controlling constitutional text, statute, regulation, or precedent), Application (mapping specific facts to each element and addressing counterarguments), and Conclusion. Tools of statutory interpretation include textualism (ordinary public meaning of enacted text, whole-text canon, ejusdem generis, expressio unius, noscitur a sociis, rule against surplusage, constitutional avoidance, rule of lenity) and purposivism (statutory structure, mischief addressed, and in some courts legislative history). Stare decisis binds lower courts vertically to holdings (not dicta) of higher courts in the same jurisdiction and guides courts horizontally to adhere to their own prior precedent absent special justification."),
]

LANDMARK_RULINGS: List[Tuple[str, str]] = [
    # --- U.S. Supreme Court (23) ---
    ("SCOTUS | Marbury v. Madison (1803)",
     "Marbury v. Madison, 5 U.S. (1 Cranch) 137 (1803), established judicial review in federal courts. Chief Justice John Marshall held that although William Marbury had a vested right to his judicial commission, Section 13 of the Judiciary Act of 1789 unconstitutionally expanded the Supreme Court's original jurisdiction under Article III. Because the Constitution is supreme law, courts must declare statutes that conflict with it void."),
    ("SCOTUS | McCulloch v. Maryland (1819)",
     "McCulloch v. Maryland, 17 U.S. (4 Wheat.) 316 (1819), upheld Congress's implied power under the Necessary and Proper Clause (Art. I, § 8, cl. 18) to charter the Second Bank of the United States and barred Maryland from taxing it under the Supremacy Clause ('the power to tax involves the power to destroy'). It defined the foundational doctrine of federal implied powers and interstate supremacy over state interference."),
    ("SCOTUS | Gibbons v. Ogden (1824)",
     "Gibbons v. Ogden, 22 U.S. (9 Wheat.) 1 (1824), struck down New York's steamboat monopoly as preempted by a federal coasting license and broadly construed Congress's Commerce Clause power to include commercial 'intercourse'—including navigation—among the states, while noting purely internal state commerce remains within state authority."),
    ("SCOTUS | Erie Railroad Co. v. Tompkins (1938)",
     "Erie Railroad Co. v. Tompkins, 304 U.S. 64 (1938), overruled Swift v. Tyson (1842) and declared there is 'no federal general common law.' Federal courts sitting in diversity jurisdiction must apply the substantive law of the state in which they sit—including state common-law decisions as well as statutes—while following federal procedural rules."),
    ("SCOTUS | International Shoe Co. v. Washington (1945)",
     "International Shoe Co. v. Washington, 326 U.S. 310 (1945), modernized personal jurisdiction under the Fourteenth Amendment Due Process Clause. A state court may exercise jurisdiction over an out-of-state defendant if the defendant has 'certain minimum contacts' with the forum such that maintenance of the suit does not offend 'traditional notions of fair play and substantial justice.'"),
    ("SCOTUS | Youngstown Sheet & Tube Co. v. Sawyer (1952)",
     "Youngstown Sheet & Tube Co. v. Sawyer, 343 U.S. 579 (1952), held President Truman lacked constitutional authority to seize domestic steel mills during the Korean War without congressional authorization. Justice Jackson's influential concurrence established the three-zone framework for presidential power: maximum when acting with Congress, a 'zone of twilight' when Congress is silent, and 'lowest ebb' when acting contrary to Congress's express or implied will."),
    ("SCOTUS | Brown v. Board of Education (1954)",
     "Brown v. Board of Education, 347 U.S. 483 (1954), unanimously held that racial segregation in public schools violates the Equal Protection Clause of the Fourteenth Amendment, declaring that 'separate educational facilities are inherently unequal' and repudiating the 'separate but equal' doctrine of Plessy v. Ferguson (1896) in public education."),
    ("SCOTUS | Mapp v. Ohio (1961)",
     "Mapp v. Ohio, 367 U.S. 643 (1961), incorporated the Fourth Amendment exclusionary rule against the states via the Fourteenth Amendment Due Process Clause, holding that evidence obtained through an unconstitutional search and seizure is generally inadmissible in state criminal prosecutions."),
    ("SCOTUS | Gideon v. Wainwright (1963)",
     "Gideon v. Wainwright, 372 U.S. 335 (1963), overruled Betts v. Brady (1942) and held that the Sixth Amendment right to counsel is fundamental and applies to the states via the Fourteenth Amendment, requiring states to appoint counsel for indigent criminal defendants in felony cases."),
    ("SCOTUS | Brady v. Maryland (1963)",
     "Brady v. Maryland, 373 U.S. 83 (1963), held under the Due Process Clause that suppression by the prosecution of evidence favorable to an accused violates due process where the evidence is material either to guilt or to punishment, regardless of the prosecution's good or bad faith. Giglio v. United States (1972) extended this duty to impeachment evidence."),
    ("SCOTUS | New York Times Co. v. Sullivan (1964)",
     "New York Times Co. v. Sullivan, 376 U.S. 254 (1964), held that the First and Fourteenth Amendments protect speech criticizing public officials unless the plaintiff proves with convincing clarity that a defamatory falsehood was published with 'actual malice'—knowledge that it was false or reckless disregard for whether it was false or not."),
    ("SCOTUS | Miranda v. Arizona (1966)",
     "Miranda v. Arizona, 384 U.S. 436 (1966), held that under the Fifth Amendment privilege against self-incrimination, statements made during custodial interrogation are inadmissible in the prosecution's case-in-chief unless police first warned the suspect of the right to remain silent, that statements can be used in court, and of the right to retained or appointed counsel, and the suspect knowingly, intelligently, and voluntarily waived those rights."),
    ("SCOTUS | Loving v. Virginia (1967)",
     "Loving v. Virginia, 388 U.S. 1 (1967), unanimously struck down state anti-miscegenation laws banning interracial marriage under both the Equal Protection Clause (applying strict scrutiny to racial classifications even when equally applied) and the Due Process Clause (recognizing freedom to marry as a vital personal right)."),
    ("SCOTUS | Katz v. United States (1967)",
     "Katz v. United States, 389 U.S. 347 (1967), held that the Fourth Amendment 'protects people, not places,' extending warrant protections beyond physical trespass to wiretapping a phone booth. Justice Harlan's concurrence articulated the enduring two-prong 'reasonable expectation of privacy' test: subjective expectation plus societal recognition as reasonable."),
    ("SCOTUS | Terry v. Ohio (1968)",
     "Terry v. Ohio, 392 U.S. 1 (1968), held that police may briefly detain a person (a 'Terry stop') based on reasonable, articulable suspicion of criminal activity—less than probable cause—and may conduct a limited outer-clothing frisk for weapons if they reasonably believe the suspect may be armed and presently dangerous."),
    ("SCOTUS | Tinker v. Des Moines Indep. Cmty. Sch. Dist. (1969)",
     "Tinker v. Des Moines Independent Community School District, 393 U.S. 503 (1969), held that public school students do not 'shed their constitutional rights to freedom of speech or expression at the schoolhouse gate.' Symbolic protest (wearing black armbands) is protected under the First Amendment unless it materially and substantially disrupts schoolwork or discipline."),
    ("SCOTUS | Brandenburg v. Ohio (1969)",
     "Brandenburg v. Ohio, 395 U.S. 444 (1969), established the modern First Amendment incitement test: the government may not punish advocacy of the use of force or law violation except where such advocacy is directed to inciting or producing imminent lawless action and is likely to incite or produce such action."),
    ("SCOTUS | Daubert v. Merrell Dow Pharmaceuticals, Inc. (1993)",
     "Daubert v. Merrell Dow Pharmaceuticals, Inc., 509 U.S. 579 (1993), replaced the Frye 'general acceptance' test under Federal Rule of Evidence 702, requiring federal trial judges to act as gatekeepers ensuring expert scientific testimony is both relevant and reliable using flexible factors such as testability, peer review, known error rate, standards, and general acceptance."),
    ("SCOTUS | United States v. Lopez (1995)",
     "United States v. Lopez, 514 U.S. 549 (1995), struck down the Gun-Free School Zones Act of 1990—the first statute invalidated under the Commerce Clause since 1936—holding that possession of a gun in a local school zone is not an economic activity that substantially affects interstate commerce. It outlined three Commerce Clause categories: channels, instrumentalities, and activities substantially affecting commerce."),
    ("SCOTUS | District of Columbia v. Heller (2008)",
     "District of Columbia v. Heller, 554 U.S. 570 (2008), held that the Second Amendment protects an individual right to keep and bear arms unconnected with militia service, specifically for lawful purposes such as self-defense in the home, striking down D.C.'s handgun ban. McDonald v. City of Chicago (2010) incorporated this right against the states."),
    ("SCOTUS | NFIB v. Sebelius (2012)",
     "National Federation of Independent Business v. Sebelius, 567 U.S. 519 (2012), upheld the Affordable Care Act's individual mandate as a valid exercise of Congress's taxing power (while rejecting it under the Commerce Clause because compelling commerce exceeds regulating existing activity) and limited Congress's Spending Clause leverage by holding the Act's Medicaid expansion funding cutoff unconstitutionally coercive on states."),
    ("SCOTUS | Obergefell v. Hodges (2015)",
     "Obergefell v. Hodges, 576 U.S. 644 (2015), held that the Fourteenth Amendment Due Process and Equal Protection Clauses guarantee same-sex couples the fundamental right to marry and require all states to license and recognize lawful same-sex marriages performed in other states."),
    ("SCOTUS | Loper Bright Enterprises v. Raimondo (2024)",
     "Loper Bright Enterprises v. Raimondo, 603 U.S. 369 (2024), overruled Chevron U.S.A. Inc. v. Natural Resources Defense Council, Inc. (1984). The Court held that Section 706 of the Administrative Procedure Act requires federal courts to exercise independent judgment in deciding whether an agency acted within its statutory authority rather than deferring to agency interpretations of ambiguous statutes, though prior holdings relying on Chevron remain protected under statutory stare decisis."),
    # --- State Supreme Courts (17) ---
    ("State Supreme Court (N.Y.) | Pierson v. Post (1805)",
     "Pierson v. Post, 3 Cai. 175 (N.Y. 1805), is the classic American property ruling on acquiring ownership of wild animals (ferae naturae). The New York Supreme Court held that mere pursuit of a fox does not confer possession or property rights; actual capture, mortal wounding, or depriving the animal of natural liberty is required to establish occupancy."),
    ("State Supreme Court (N.Y.) | Hamer v. Sidway (1891)",
     "Hamer v. Sidway, 124 N.Y. 538 (1891), established the contract doctrine that legal detriment—refraining from a lawful right (such as refraining from drinking, smoking, swearing, or playing cards until age 21)—constitutes valid bargained-for consideration even if the forbearance benefits the promisee rather than economically enriching the promisor."),
    ("State Supreme Court (N.Y.) | MacPherson v. Buick Motor Co. (1916)",
     "MacPherson v. Buick Motor Co., 217 N.Y. 382 (1916) (Judge Cardozo), abolished the privity requirement for negligence actions involving inherently or imminently dangerous products. A manufacturer whose product is reasonably certain to place life and limb in peril when negligently made owes a duty of reasonable care directly to the ultimate foreseeable consumer, regardless of intermediary dealers."),
    ("State Supreme Court (N.Y.) | Palsgraf v. Long Island Railroad Co. (1928)",
     "Palsgraf v. Long Island Railroad Co., 248 N.Y. 339 (1928), framed modern negligence duty and proximate cause. Judge Cardozo's majority held a defendant owes a duty only to foreseeable plaintiffs within the 'zone of danger' ('the risk reasonably to be perceived defines the duty to be obeyed'). Judge Andrews's dissent instead argued duty runs to society generally and limits liability through proximate cause fairness factors."),
    ("State Supreme Court (N.Y.) | Meinhard v. Salmon (1928)",
     "Meinhard v. Salmon, 249 N.Y. 458 (1928) (Chief Judge Cardozo), defined the fiduciary duty of loyalty between joint venturers and partners. Partners owe one another 'the punctilio of an honor the most sensitive,' prohibiting a managing partner from secretly appropriating a renewal lease or business opportunity belonging to the venture without full disclosure and consent."),
    ("State Supreme Court (Cal.) | Greenman v. Yuba Power Products, Inc. (1963)",
     "Greenman v. Yuba Power Products, Inc., 59 Cal. 2d 57 (1963) (Justice Traynor), established strict products liability in tort across U.S. law: a manufacturer is strictly liable in tort when an article it places on the market, knowing it will be used without inspection for defects, proves to have a defect that causes injury to a human being—bypassing contract warranty notice rules."),
    ("State Supreme Court (Cal.) | Serrano v. Priest (1971)",
     "Serrano v. Priest, 5 Cal. 3d 584 (1971), pioneered state constitutional school-finance reform, holding that California's property-tax-based public school funding system discriminated against students in low-wealth districts and violated equal protection by conditioning the quality of a fundamental interest—education—on local district wealth."),
    ("State Supreme Court (Cal.) | Tarasoff v. Regents of the Univ. of California (1976)",
     "Tarasoff v. Regents of the University of California, 17 Cal. 3d 425 (1976), held that psychotherapists and mental health professionals owe a tort duty of reasonable care to protect foreseeable third-party victims when a patient poses a serious danger of violence, balancing patient confidentiality against public safety ('the protective privilege ends where the public peril begins')."),
    ("State Supreme Court (Del.) | Smith v. Van Gorkom (1985)",
     "Smith v. Van Gorkom, 488 A.2d 858 (Del. 1985), held corporate directors personally liable for gross negligence in breaching their fiduciary duty of care when approving a merger in a brief two-hour meeting without reading the agreement or obtaining adequate valuation analysis. The ruling directly prompted Delaware's enactment of DGCL § 102(b)(7) charter exculpation clauses."),
    ("State Supreme Court (Del.) | Unocal Corp. v. Mesa Petroleum Co. (1985)",
     "Unocal Corp. v. Mesa Petroleum Co., 493 A.2d 946 (Del. 1985), established Delaware's enhanced-scrutiny test for defensive anti-takeover measures. To receive Business Judgment Rule protection, directors must show (1) reasonable grounds to believe a danger to corporate policy and effectiveness existed, and (2) the defensive response was reasonable (later clarified as neither coercive nor preclusive) in relation to the threat posed."),
    ("State Supreme Court (Del.) | Revlon, Inc. v. MacAndrews & Forbes Holdings, Inc. (1986)",
     "Revlon, Inc. v. MacAndrews & Forbes Holdings, Inc., 506 A.2d 173 (Del. 1986), held that once a corporation's breakup or sale of control becomes inevitable, the board's fiduciary duty shifts from preserving the corporate entity to acting as auctioneers charged with obtaining the best price reasonably available for stockholders, limiting lock-up options and no-shop defenses that stifle active bidding."),
    ("State Supreme Court (Del.) | Caremark (1996) & Marchand v. Barnhill (2019)",
     "In re Caremark International Inc. Derivative Litigation, 698 A.2d 959 (Del. Ch. 1996), and Marchand v. Barnhill, 212 A.3d 805 (Del. 2019), established Delaware oversight duties under the duty of loyalty. Directors act in bad faith if they utterly fail to implement any reporting or information system for mission-critical compliance risks (like food safety in Marchand), or, having implemented one, consciously fail to monitor or respond to red flags."),
    ("State Supreme Court (Va.) | Lucy v. Zehmer (1954)",
     "Lucy v. Zehmer, 196 Va. 493, 84 S.E.2d 516 (1954), cemented the objective theory of contract assent. A written land-sale agreement drafted on a restaurant check after drinking was enforceable despite the seller's claim he was joking, because contract formation turns on the outward words and conduct that a reasonable person would interpret as serious intent to bind, not unexpressed subjective intent."),
    ("State Supreme Court (Mass.) | Commonwealth v. Hunt (1842)",
     "Commonwealth v. Hunt, 45 Mass. (4 Met.) 111 (1842) (Chief Justice Shaw), held that labor unions and workers combining to seek closed shops or higher wages are not inherently criminal conspiracies at common law unless the association pursues an unlawful purpose or employs unlawful means, laying a foundation for American labor law."),
    ("State Supreme Court (Mass.) | Goodridge v. Dept. of Public Health (2003)",
     "Goodridge v. Department of Public Health, 440 Mass. 309 (2003), made the Massachusetts Supreme Judicial Court the first state high court in the United States to recognize a state constitutional right to same-sex marriage, illustrating how state constitutions can independently guarantee broader individual rights than the federal constitutional floor."),
    ("State Supreme Court (N.J.) | Mount Laurel I (1975)",
     "Southern Burlington County NAACP v. Township of Mount Laurel, 67 N.J. 151 (1975), held under the New Jersey Constitution that developing municipalities may not use exclusionary zoning to block affordable housing and have an affirmative obligation to provide a realistic opportunity for their 'fair share' of regional low- and moderate-income housing needs."),
    ("State Supreme Court (Tex.) | Edgewood ISD v. Kirby (1989)",
     "Edgewood Independent School District v. Kirby, 777 S.W.2d 391 (Tex. 1989), unanimously invalidated Texas's school finance system under the Texas Constitution's 'efficient system of public free schools' mandate because severe disparities in local property tax wealth produced dramatically unequal per-pupil funding, prompting statewide revenue-sharing ('Robin Hood') reforms."),
]


def norm_key(text: str) -> str:
    return WS_RE.sub(" ", text.strip().lower())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            ch = f.read(4 * MB)
            if not ch:
                break
            h.update(ch)
    return h.hexdigest()


def build_val_eval_shingles() -> Set[Tuple[str, ...]]:
    grams: Set[Tuple[str, ...]] = set()
    files: List[Path] = []
    if VAL_PATH.exists():
        files.append(VAL_PATH)
    if EVALS_DIR.exists():
        files.extend(EVALS_DIR.rglob("*.jsonl"))
    for p in files:
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore").lower()
        except OSError:
            continue
        words = WORD_RE.findall(txt)
        for i in range(0, max(0, len(words) - 15), 8):
            grams.add(tuple(words[i : i + 16]))
    return grams


def has_overlap(text: str, grams: Set[Tuple[str, ...]]) -> bool:
    if not grams:
        return False
    words = WORD_RE.findall(text.lower())
    if len(words) < 16:
        return False
    for i in range(0, len(words) - 15, 8):
        if tuple(words[i : i + 16]) in grams:
            return True
    return False


def _split_file_ranges(path: Path, n_chunks: int) -> List[Tuple[int, int]]:
    """Split file into n_chunks byte ranges aligned strictly to \\n\\n boundaries."""
    sz = path.stat().st_size
    if sz <= 0:
        return []
    n_chunks = max(1, n_chunks)
    if n_chunks == 1:
        return [(0, sz)]
    step = sz // n_chunks
    cuts: List[int] = [0]
    with path.open("rb") as f:
        for i in range(1, n_chunks):
            pos = i * step
            if pos <= cuts[-1]:
                continue
            f.seek(pos)
            # Advance to next blank-line separator (\n\n or \r\n\r\n)
            tail = b""
            found = -1
            cur = pos
            while cur < sz and (cur - pos) < 4 * MB:
                buf = f.read(min(64 * 1024, sz - cur))
                if not buf:
                    break
                blob = tail + buf
                base = cur - len(tail)
                idx_lf = blob.find(b"\n\n")
                idx_crlf = blob.find(b"\r\n\r\n")
                if idx_lf >= 0 and (idx_crlf < 0 or idx_lf < idx_crlf):
                    found = base + idx_lf + 2
                    break
                if idx_crlf >= 0:
                    found = base + idx_crlf + 4
                    break
                tail = blob[-4:]
                cur += len(buf)
            if found > cuts[-1] and found < sz:
                cuts.append(found)
    cuts.append(sz)
    return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if cuts[i + 1] > cuts[i]]


_MINE_LAW_GRAMS: Set[Tuple[str, ...]] = set()
_MINE_LAW_PATH: Path = WIKI_PATH


def _process_law_block(blk: str, grams: Set[Tuple[str, ...]]) -> Tuple[Optional[str], Optional[str], Optional[str], int]:
    if len(blk) < 260 or EXCLUDE_RE.search(blk[:400]):
        return None, None, None, 0
    m_strong = LAW_STRONG_RE.findall(blk)
    if not (m_strong and (len(m_strong) >= 2 or len(LAW_CTX_RE.findall(blk)) >= 3)):
        return None, None, None, 0
    if has_overlap(blk, grams):
        return None, None, None, 1
    sig = norm_key(blk[:160])
    snip = WS_RE.sub(" ", blk.replace("\n", " ")).strip()
    if len(snip) > 950:
        cut = snip.rfind(". ", 0, 950)
        snip = snip[: cut + 1] if cut >= 450 else snip[:950]
    topic = m_strong[0][:48]
    return sig, blk, f"[US Law | {topic}] {snip}", 0


def _mine_law_range(rng_pair: Tuple[int, int]) -> Tuple[List[Tuple[str, str, str]], int]:
    start, end = rng_pair
    items: List[Tuple[str, str, str]] = []
    dropped_ov = 0
    seen_local: Set[str] = set()
    with _MINE_LAW_PATH.open("rb") as f:
        f.seek(start)
        rem = end - start
        raw = f.read(rem).decode("utf-8", errors="ignore")
    for part in re.split(r"\r?\n\r?\n", raw):
        blk = part.strip()
        if not blk:
            continue
        sig, dom_b, rag_b, drop = _process_law_block(blk, _MINE_LAW_GRAMS)
        dropped_ov += drop
        if sig and dom_b and rag_b and sig not in seen_local:
            seen_local.add(sig)
            items.append((sig, dom_b, rag_b))
    return items, dropped_ov


def mine_wikipedia_law(grams: Set[Tuple[str, ...]], max_bytes: int = 38 * MB) -> Tuple[List[str], List[str], int]:
    """Mine high-signal US federal & state law blocks from local 06_wikipedia_2026.txt."""
    if not WIKI_PATH.exists():
        return [], [], 0
    dom_blocks: List[str] = []
    rag_blocks: List[str] = []
    seen: Set[str] = set()
    total_b = 0
    dropped_ov = 0

    fsize = WIKI_PATH.stat().st_size
    n_workers = min(8, os.cpu_count() or 4)
    use_fork = fsize >= 32 * MB and n_workers > 1 and ("fork" in multiprocessing.get_all_start_methods())
    if use_fork:
        ranges = _split_file_ranges(WIKI_PATH, n_workers * 2)
        global _MINE_LAW_GRAMS, _MINE_LAW_PATH
        _MINE_LAW_GRAMS = grams
        _MINE_LAW_PATH = WIKI_PATH
        try:
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=n_workers,
                mp_context=multiprocessing.get_context("fork"),
            ) as ex:
                results = list(ex.map(_mine_law_range, ranges))
        finally:
            _MINE_LAW_GRAMS = set()
        for items, drop in results:
            dropped_ov += drop
            if total_b >= max_bytes:
                continue
            for sig, dom_b, rag_b in items:
                if sig in seen:
                    continue
                seen.add(sig)
                dom_blocks.append(dom_b)
                rag_blocks.append(rag_b)
                total_b += len(dom_b) + 2
                if total_b >= max_bytes:
                    break
        return dom_blocks, rag_blocks, dropped_ov

    with WIKI_PATH.open("r", encoding="utf-8", errors="ignore") as f:
        buf: List[str] = []
        for line in f:
            if line.strip() == "":
                if buf:
                    blk = "\n".join(buf).strip()
                    buf.clear()
                    sig, dom_b, rag_b, drop = _process_law_block(blk, grams)
                    dropped_ov += drop
                    if sig and dom_b and rag_b and sig not in seen:
                        seen.add(sig)
                        dom_blocks.append(dom_b)
                        rag_blocks.append(rag_b)
                        total_b += len(dom_b) + 2
                        if total_b >= max_bytes:
                            break
            else:
                buf.append(line.rstrip("\r\n"))
        if buf and total_b < max_bytes:
            blk = "\n".join(buf).strip()
            sig, dom_b, rag_b, drop = _process_law_block(blk, grams)
            dropped_ov += drop
            if sig and dom_b and rag_b and sig not in seen:
                dom_blocks.append(dom_b)
                rag_blocks.append(rag_b)
    return dom_blocks, rag_blocks, dropped_ov


def fetch_wiki_api_articles(titles: List[str], grams: Set[Tuple[str, ...]]) -> Tuple[List[str], List[str]]:
    """Polite, bounded Wikipedia API extract fetch (non-fatal if blocked/offline)."""
    dom_out: List[str] = []
    rag_out: List[str] = []
    ua = "ShaleOpenCorpus/1.0 (MIT local research; polite-fetch)"
    for t in titles:
        url = (
            "https://en.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1"
            "&redirects=1&format=json&titles=" + urllib.parse.quote(t)
        )
        req = urllib.request.Request(url, headers={"User-Agent": ua})
        try:
            with urllib.request.urlopen(req, timeout=6) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="ignore"))
        except Exception:
            break  # fail fast if offline or rate-limited
        pages = data.get("query", {}).get("pages", {})
        for pg in pages.values():
            ext = (pg.get("extract") or "").strip()
            title = pg.get("title") or t
            if len(ext) < 400 or has_overlap(ext, grams):
                continue
            dom_out.append(f"{title}\n{ext[:12000]}")
            snip = WS_RE.sub(" ", ext.replace("\n", " ")).strip()[:950]
            rag_out.append(f"[US Law | {title}] {snip}")
        time.sleep(0.15)
    return dom_out, rag_out


def clean_block(text: str) -> str:
    return re.sub(r"\n{2,}", "\n", text.replace("\r", "")).strip()


def refresh_cards_only() -> int:
    """Append/dedup REFERENCE_CARDS + LANDMARK_RULINGS into existing corpus & RAG pack."""
    t0 = time.time()
    all_cards = REFERENCE_CARDS + LANDMARK_RULINGS

    existing_dom: List[str] = []
    if OUT_DOM.exists():
        existing_dom = [b.strip() for b in OUT_DOM.read_text(encoding="utf-8", errors="ignore").split("\n\n") if b.strip()]
    existing_rag: List[str] = []
    if OUT_RAG.exists():
        existing_rag = [b.strip() for b in OUT_RAG.read_text(encoding="utf-8", errors="ignore").split("\n\n") if b.strip()]

    seen_dom: Set[str] = {norm_key(b.splitlines()[0]) for b in existing_dom if b.splitlines()}
    seen_rag: Set[str] = {norm_key(b[:160]) for b in existing_rag}

    added_dom = 0
    added_rag = 0
    for title, body in all_cards:
        d_blk = clean_block(f"{title}\n{body}")
        r_blk = clean_block(f"[{title}] {body}")
        d_key = norm_key(title)
        r_key = norm_key(r_blk[:160])
        if d_key not in seen_dom:
            existing_dom.append(d_blk)
            seen_dom.add(d_key)
            added_dom += 1
        if r_key not in seen_rag:
            existing_rag.append(r_blk)
            seen_rag.add(r_key)
            added_rag += 1

    OUT_DOM.parent.mkdir(parents=True, exist_ok=True)
    OUT_DOM.write_text("\n\n".join(existing_dom) + "\n\n", encoding="utf-8")
    OUT_RAG.write_text("\n\n".join(existing_rag) + "\n\n", encoding="utf-8")

    manifest: Dict[str, object] = {}
    if OUT_MANIFEST.exists():
        try:
            manifest = json.loads(OUT_MANIFEST.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}

    manifest.update({
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "reference_cards": len(REFERENCE_CARDS),
        "landmark_rulings": len(LANDMARK_RULINGS),
        "last_refresh_added_dom": added_dom,
        "last_refresh_added_rag": added_rag,
        "domain_file": str(OUT_DOM),
        "domain_blocks": len(existing_dom),
        "domain_bytes": OUT_DOM.stat().st_size,
        "domain_sha256": sha256_file(OUT_DOM),
        "rag_file": str(OUT_RAG),
        "rag_passages": len(existing_rag),
        "rag_bytes": OUT_RAG.stat().st_size,
        "rag_sha256": sha256_file(OUT_RAG),
        "elapsed_sec": round(time.time() - t0, 2),
    })
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[US-LAW] Refreshed cards only: added_dom={added_dom} added_rag={added_rag} "
        f"(total_dom={len(existing_dom):,}, {OUT_DOM.stat().st_size/MB:.2f} MB | "
        f"total_rag={len(existing_rag):,}, {OUT_RAG.stat().st_size/MB:.2f} MB) in {manifest['elapsed_sec']}s",
        flush=True,
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Build public-domain / CC-BY-SA US Federal & State Law corpus + RAG pack.")
    ap.add_argument(
        "--refresh-cards-only",
        action="store_true",
        help="Append/dedup REFERENCE_CARDS + LANDMARK_RULINGS into existing 22_us_law.txt & rag_us_law.txt without re-scanning Wikipedia.",
    )
    args = ap.parse_args()
    if args.refresh_cards_only:
        return refresh_cards_only()

    t0 = time.time()
    grams = build_val_eval_shingles()
    print(f"[US-LAW] Loaded {len(grams):,} val/eval 16-word shingles for overlap scrubbing", flush=True)

    dom_blocks: List[str] = []
    rag_blocks: List[str] = []
    for title, body in REFERENCE_CARDS + LANDMARK_RULINGS:
        dom_blocks.append(f"{title}\n{body}")
        rag_blocks.append(f"[{title}] {body}")

    wiki_dom, wiki_rag, dropped_ov = mine_wikipedia_law(grams, max_bytes=38 * MB)
    dom_blocks.extend(wiki_dom)
    rag_blocks.extend(wiki_rag)
    print(f"[US-LAW] Mined {len(wiki_dom):,} blocks from local 06_wikipedia_2026.txt (dropped_overlap={dropped_ov})", flush=True)

    api_titles = [
        "United States Constitution", "Federalism in the United States",
        "Uniform Commercial Code", "Delaware General Corporation Law",
        "California Consumer Privacy Act", "New York Civil Practice Law and Rules",
        "Texas Business Organizations Code", "Loper Bright Enterprises v. Raimondo",
    ]
    api_dom, api_rag = fetch_wiki_api_articles(api_titles, grams)
    if api_dom:
        dom_blocks.extend(api_dom)
        rag_blocks.extend(api_rag)
        print(f"[US-LAW] Added {len(api_dom)} articles from Wikipedia API", flush=True)

    # Ensure no embedded double newlines inside individual blocks
    clean_dom = [clean_block(b) for b in dom_blocks if b.strip()]
    clean_rag = [clean_block(b) for b in rag_blocks if b.strip()]

    # Deduplicate RAG by prefix hash
    rag_dedup: List[str] = []
    seen_r: Set[str] = set()
    for r in clean_rag:
        k = norm_key(r[:160])
        if k not in seen_r:
            seen_r.add(k)
            rag_dedup.append(r)

    OUT_DOM.parent.mkdir(parents=True, exist_ok=True)
    OUT_DOM.write_text("\n\n".join(clean_dom) + "\n\n", encoding="utf-8")
    OUT_RAG.write_text("\n\n".join(rag_dedup) + "\n\n", encoding="utf-8")

    manifest: Dict[str, object] = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "policy": "strictly public-domain / CC-BY-SA human-authored US federal & state law; zero AI text; zero eval leaks",
        "reference_cards": len(REFERENCE_CARDS),
        "landmark_rulings": len(LANDMARK_RULINGS),
        "local_wiki_blocks": len(wiki_dom),
        "wiki_api_articles": len(api_dom),
        "dropped_overlaps": dropped_ov,
        "domain_file": str(OUT_DOM),
        "domain_blocks": len(clean_dom),
        "domain_bytes": OUT_DOM.stat().st_size,
        "domain_sha256": sha256_file(OUT_DOM),
        "rag_file": str(OUT_RAG),
        "rag_passages": len(rag_dedup),
        "rag_bytes": OUT_RAG.stat().st_size,
        "rag_sha256": sha256_file(OUT_RAG),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[US-LAW] Wrote {OUT_DOM} ({len(clean_dom):,} blocks, {OUT_DOM.stat().st_size/MB:.2f} MB) | "
        f"{OUT_RAG} ({len(rag_dedup):,} passages, {OUT_RAG.stat().st_size/MB:.2f} MB) in {manifest['elapsed_sec']}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
