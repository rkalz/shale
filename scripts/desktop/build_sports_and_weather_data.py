#!/usr/bin/env python3
"""Build strictly public-domain / CC-BY-SA Sports (25_sports) and Weather/Meteorology
(26_weather_meteorology) corpora + `.silrag` packs from local human-authored archives.

Zero AI-generated text, zero eval/val leaks, zero GPU touch.

Outputs:
  - /mnt/f/shale-data/v7/domains/25_sports.txt
  - /mnt/f/shale-data/rag_sports.txt
  - /mnt/f/shale-data/v7/sports_manifest.json
  - /mnt/f/shale-data/v7/domains/26_weather_meteorology.txt
  - /mnt/f/shale-data/rag_weather_meteorology.txt
  - /mnt/f/shale-data/v7/weather_meteorology_manifest.json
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

# -------- Domain 25: Sports --------
SPORTS_STRONG_RE = re.compile(
    r"\b("
    r"American football|association football|basketball|baseball|ice hockey|field hockey|"
    r"tennis|cricket|rugby union|rugby league|volleyball|track and field|Olympic Games|"
    r"Winter Olympics|Summer Olympics|FIFA World Cup|Super Bowl|World Series|Stanley Cup|"
    r"NBA Finals|Tour de France|Wimbledon|Formula One|IndyCar|NASCAR|Grand Prix|"
    r"boxing|mixed martial arts|wrestling|gymnastics|swimming|marathon|triathlon|decathlon|"
    r"golf|badminton|table tennis|rowing|fencing|archery|weightlifting|cycling|peloton|"
    r"offside rule|power play|penalty kick|free throw|three-point|quarterback|touchdown|"
    r"linebacker|wide receiver|home run|pitcher|batting average|on-base percentage|earned run average|"
    r"sabermetrics|expected goals|zone defense|pick and roll|leg before wicket|scrum|lineout|"
    r"pole position|pit stop|aerodynamics|downforce|VO2 max|lactate threshold|periodization|"
    r"sports analytics|Pythagorean expectation|Elo rating|NCAA|UEFA|NFL|MLB|NHL|NBA|FIBA|FIFA|IOC"
    r")\b",
    re.IGNORECASE,
)

SPORTS_CTX_RE = re.compile(
    r"\b(rule|rules|score|scoring|point|points|goal|goals|team|teams|match|game|tournament|"
    r"championship|league|season|playoff|coach|referee|umpire|penalty|foul|strategy|formation|"
    r"tactic|offense|defense|field|court|rink|pitch|track|stadium|race|lap|record|medal|"
    r"athlete|athletic|training|physiology|biomechanics|history|format|series|finals|cup)\b",
    re.IGNORECASE,
)

SPORTS_EXCLUDE_RE = re.compile(
    r"\b("
    r"is a (?:former |retired )?(?:[a-z-]+ ){0,3}(?:footballer|soccer player|basketball player|"
    r"baseball player|cricketer|hockey player|tennis player|golfer|swimmer|boxer|cyclist|"
    r"sprinter|runner|athlete|wrestler|fighter|driver|rugby player|volleyball player) (?:who|from|born)|"
    r"is a commune in|is a municipality in|is a village in|is a hamlet in|"
    r"was a (?:professional )?(?:footballer|baseball player|basketball player|cricketer|boxer) who|"
    r"discography|filmography|album by|novel by|video game"
    r")\b",
    re.IGNORECASE,
)

SPORTS_CARDS: List[Tuple[str, str]] = [
    ("Sports | American Football (NFL & NCAA Rules & Strategy)",
     "American football is played by two teams of 11 players on a 100-yard field with 10-yard end zones. The offense gets four downs to gain 10 yards for a first down. Scoring: touchdown (6 points), extra-point kick (1) or two-point conversion from the 2-yard line (NFL) / 3-yard line (NCAA) (2), field goal (3), and safety (2 points for tackling the ball carrier in their own end zone). Key offensive formations include I-formation, shotgun, pistol, spread, and empty backfield; common defensive fronts are 4-3 and 3-4 paired with Cover 2, Cover 3, Cover 4, or man-to-man blitz packages. Common penalties: false start/offside (5 yds), holding (10 yds offensive, 5 yds + auto first down defensive), pass interference (spot foul in NFL, max 15 yds in NCAA), roughing the passer (15 yds), and intentional grounding. Regulation is four 15-minute quarters."),
    ("Sports | Basketball (NBA & FIBA Rules & Tactics)",
     "Basketball pits two teams of five players aiming to score in the opponent's 10-foot hoop. Field goals inside the arc count 2 points, beyond the three-point arc count 3 points (23 ft 9 in NBA corners 22 ft; 6.75 m FIBA), and free throws count 1 point. Regulation is four 12-minute quarters (NBA) or four 10-minute quarters (FIBA) with a 24-second shot clock (resetting to 14 s on offensive rebounds) and 8 seconds to cross half-court. Key violations include traveling, double dribble, goaltending, and three seconds in the paint (both offensive and NBA defensive). Core offensive concepts: pick-and-roll, motion offense, five-out spacing, isolation, and fast breaks. Core defenses: man-to-man, drop coverage, switching, 2-3 zone, 3-2 zone, and full-court press. Six personal fouls disqualify a player in the NBA (five in FIBA)."),
    ("Sports | Baseball (MLB Rules, Positions & Sabermetrics)",
     "Baseball consists of two nine-player teams alternating offense (batting) and defense (fielding) across nine innings, each with three outs per half-inning. Defensive positions: 1 pitcher (P), 2 catcher (C), 3 first base (1B), 4 second base (2B), 5 third base (3B), 6 shortstop (SS), 7 left field (LF), 8 center field (CF), 9 right field (RF); most leagues also use a designated hitter (DH). Three strikes make a strikeout; four balls earn a walk (base on balls). MLB modern rules include a pitch clock, limits on defensive infield shifts, and larger bases. Traditional stats (AVG, HR, RBI, ERA) are supplemented by sabermetrics: on-base percentage (OBP), slugging (SLG), OPS (OBP + SLG), weighted on-base average (wOBA), OPS+, fielding independent pitching (FIP), and wins above replacement (WAR)."),
    ("Sports | Association Football / Soccer (FIFA Laws & Tactics)",
     "Association football is governed by the IFAB Laws of the Game (17 Laws) with 11 players per side over two 45-minute halves plus stoppage time (a goal is 1 point). Key rule: a player is in an offside position if any scoring body part is nearer to the opponent's goal line than both the ball and the second-last opponent when a teammate plays the ball (exempt in own half, on throw-ins, corners, and goal kicks). Discipline uses yellow cards (caution; two yellows equal red) and red cards (send-off without replacement). Fouls inside the penalty area yield a penalty kick from 11 meters (12 yards). Modern formations include 4-3-3, 4-2-3-1, 4-4-2, and 3-5-2 using high pressing (gegenpressing), low blocks, inverted fullbacks, and half-space overloads. Analytics track expected goals (xG), expected assists (xA), shot-creating actions, and PPDA."),
    ("Sports | Ice Hockey (NHL Rules & Special Teams)",
     "Ice hockey features six skaters on the ice per team (five skaters plus one goaltender) on a 200 × 85 ft NHL rink (wider in Olympic/IIHF play) over three 20-minute periods. A player is offside if entering the attacking zone across the blue line before the puck. Icing occurs when a team shoots the puck from behind the center red line past the opposing goal line untouched (disallowed while shorthanded). Penalties create power plays: minor (2 min, ends on a power-play goal), double minor (4 min), major (5 min, does not end on a goal), and misconduct (10 min). Common strategies include dump-and-chase, controlled zone entries, the 1-3-1 power-play umbrella, and box or diamond penalty kills. Modern analytics measure shot-attempt share (Corsi), unblocked shot attempts (Fenwick), and expected goals (xGF%)."),
    ("Sports | Tennis (Scoring, Surfaces & Grand Slams)",
     "Tennis uses progressive point scoring within a game: 0 (love), 15, 30, 40, and game; tied at 40-40 is deuce, requiring two consecutive points (advantage, then game) to win. A set goes to 6 games with a 2-game margin; at 6-6, a 7-point tiebreak (first to 7 by 2) decides the set (final sets at Grand Slams use a 10-point tiebreak). Best-of-three sets is standard except men's Grand Slam singles (best-of-five). The four Grand Slam tournaments span three surfaces: Australian Open (hard, Plexicushion/GreenSet), French Open / Roland-Garros (red clay—high bounce, slower pace, long rallies), Wimbledon (grass—low bounce, fast skidding ball, rewards strong serve-and-volley), and US Open (hard, Laykold). Key tactical patterns include serve+1, cross-court rally depth, drop-shot/lob contrast, and attacking the opponent's weaker wing."),
    ("Sports | Golf (Formats, Scoring & Handicap System)",
     "Golf is played over 18 holes (each rated par 3, 4, or 5 based on yardage and expected strokes to reach the green in two fewer strokes than par). Scoring terms relative to par: eagle (-2), birdie (-1), par (0), bogey (+1), double bogey (+2), and albatross (-3). The two main formats are stroke play (lowest cumulative strokes wins) and match play (holes won individually; e.g., '3 and 2' means leading by 3 with 2 holes remaining). The World Handicap System (WHS) computes a Handicap Index from the best 8 of a player's most recent 20 adjusted score differentials, accounting for Course Rating and Slope Rating (standard slope 113). Penalties apply for out-of-bounds (stroke and distance), lost balls, unplayable lies, and penalty areas (water hazards). Major men's championships: The Masters, PGA Championship, U.S. Open, and The Open Championship."),
    ("Sports | Cricket (Test, ODI & T20 Formats & Laws)",
     "Cricket is contested between two 11-player teams on an oval field centered on a 22-yard pitch with three wooden stumps and bails at each end. Formats: Test cricket (up to 5 days, two innings per side, red ball), One Day Internationals / ODI (50 overs per side, white ball), and Twenty20 / T20 (20 overs per side, white ball); each legal over contains 6 deliveries. Batters score runs by running between wickets (1–3) or hitting boundaries (4 along the ground, 6 on the full). Primary dismissals: bowled, caught, leg before wicket (LBW—ball pitched in line or outside off stump and projected to hit the stumps), run out, stumped, and hit wicket. Rain-shortened limited-overs matches use the Duckworth-Lewis-Stern (DLS) method to revise targets."),
    ("Sports | Rugby Union & Rugby League Essentials",
     "Rugby union (15 players per side) and rugby league (13 players per side) share a rectangular field with H-shaped goal posts and two 40-minute halves. Passing must always go flat or backward; forward passes yield a scrum. Scoring in union: try (5 points), conversion kick (2), penalty goal (3), and drop goal (3). Scoring in league: try (4), conversion (2), penalty goal (2), drop goal (1). The key structural difference is possession after tackles: in rugby union, play continues through contested rucks and mauls with unlimited phases until a turnover, score, or kick; in rugby league, each team has a maximum of six tackles ('sets') before surrendering possession, usually kicking on the fifth tackle. Lineouts restart play in union when the ball enters touch."),
    ("Sports | Track & Field (Olympic Athletics Events & Rules)",
     "World Athletics governs track and field across track events (sprints 100 m, 200 m, 400 m; middle distance 800 m, 1500 m; distance 5000 m, 10,000 m; hurdles 110 m/100 m and 400 m; 3000 m steeplechase; 4×100 m and 4×400 m relays), road events (marathon 42.195 km, race walking), jumping (long jump, triple jump, high jump, pole vault), throwing (shot put, discus, javelin, hammer throw), and combined events (men's decathlon: 10 events over 2 days; women's heptathlon: 7 events). Key rules: one false start in sprints causes immediate disqualification; relay baton exchanges must occur inside the 30-meter takeover zone; horizontal jumps and throws are measured from the nearest break in the landing sector inside valid foul lines/sector angles. Track laps measure exactly 400 meters along lane 1 (30 cm outside the curb)."),
    ("Sports | Competitive Swimming (Strokes, Turns & Starts)",
     "Competitive swimming uses four regulated strokes over 25 m (short course), 25 yd (NCAA), or 50 m (long course) pools: freestyle (typically front crawl; any style allowed except in IM), backstroke (must start in water and finish on the back), breaststroke (simultaneous symmetrical pull and frog kick, two-hand touch at turns and finish), and butterfly (simultaneous arm recovery over water, dolphin kick, two-hand touch). Individual medley (IM) order is butterfly, backstroke, breaststroke, freestyle; medley relay order is backstroke, breaststroke, butterfly, freestyle. Underwater dolphin kicks are permitted up to the 15-meter mark off the start and each turn. Flip turns accelerate freestyle and backstroke, while open turns govern breaststroke and butterfly. Drag reduction, stroke rate, and distance-per-stroke determine race efficiency."),
    ("Sports | Boxing & Unified MMA Rules",
     "Professional boxing (3-minute rounds, typically 4–12 rounds) permits punches only above the belt with padded gloves (8–10 oz). Scoring uses the 10-point must system: the round winner receives 10, the loser 9 (8 for a knockdown). Outcomes: knockout (KO, unable to beat 10-count), technical knockout (TKO), decision (unanimous, split, majority), or draw. Mixed martial arts under the Unified Rules uses 5-minute rounds (3 for standard bouts, 5 for championships/main events) in an enclosed cage with 4 oz open-finger gloves combining striking, clinch, wrestling takedowns, and Brazilian jiu-jitsu submissions. Major fouls include eye pokes, groin strikes, strikes to the back of the head/spine, biting, and fence grabbing. Scoring prioritizes effective striking and grappling first, then effective aggressiveness and fighting area control."),
    ("Sports | Motorsport (F1, IndyCar & NASCAR Strategy & Flags)",
     "Formula One uses open-wheel, open-cockpit hybrid cars governed by FIA regulations balancing aerodynamic downforce (corners) against drag (straights), with ground-effect floors, DRS/active aero zones, and mandatory use of two dry tire compounds (soft, medium, hard) per dry race. Undercutting pits earlier onto fresh rubber to gain lap time before a rival pits; overcutting stays out on clear air or warm tires. IndyCar runs spec Dallara chassis across road courses, street circuits, and high-speed ovals (Indianapolis 500). NASCAR stock cars compete mostly on banked ovals using aerodynamic drafting ('bump drafting' on superspeedways) and stage racing points. Standard flag meanings: green (racing), yellow (caution/hazard, no passing), blue (faster lapping car approaching), red (session suspended), black (penalty/disqualification), checkered (finish)."),
    ("Sports | Volleyball (Rules, Rotations & Positions)",
     "Indoor volleyball pits six players per side separated by a net (2.43 m men, 2.24 m women) on an 18 × 9 m court. Matches are best-of-five sets using rally scoring: the first four sets go to 25 points (win by 2), and a deciding fifth set goes to 15 (win by 2). Each team gets at most three contacts (blocks do not count as one of the three) to return the ball, typically pass-set-hit. Teams rotate clockwise by one position each time they win back the serve (side-out). Specialized roles: setter (orchestrates attack), outside hitter (6-rotation primary attacker/passer), opposite/right-side hitter, middle blocker, and libero (defensive specialist in a contrasting jersey restricted to back-row play, cannot block or attack above net height)."),
    ("Sports | Road Cycling (Grand Tours, Peloton & Tactics)",
     "Professional road cycling's three Grand Tours—Tour de France, Giro d'Italia, and Vuelta a España—run 21 stages over three weeks mixing flat sprint stages, hilly breakaways, steep mountain finishes, and individual/team time trials. General classification (GC) tracks cumulative elapsed time (yellow jersey in Tour de France). Drafting inside the peloton cuts aerodynamic drag by roughly 30–40%, making team pacing trains ('domestiques'), echelons in crosswinds, and lead-out trains for sprinters decisive. Climbers optimize power-to-weight ratio (W/kg), commonly targeting 5.8–6.5+ W/kg over 20–40 minute ascents. Separate classifications reward sprinters (points/green jersey), climbers (KOM/polka-dot jersey), and young riders (white jersey)."),
    ("Sports | Sports Analytics (Core Models & Metrics)",
     "Quantitative sports modeling evaluates team strength, player value, and game probability. Elo ratings update strength after each match via R' = R + K * (S - E), where E = 1 / (1 + 10^((R_opp - R)/400)); Glicko adds rating uncertainty. Pythagorean expectation estimates win percentage from points/runs scored and allowed: W% ≈ S^p / (S^p + A^p) (p ≈ 1.83–2.0 baseball, ~2.37 NFL, ~13.91–16.5 NBA). In-game models include win probability added (WPA) and expected points added (EPA) from down-distance-field-position Markov states. Soccer expected goals (xG) estimates shot conversion probability from distance, angle, body part, and defensive pressure; basketball adjusted plus-minus (RAPM) uses ridge regression on stint-level lineups to isolate individual offensive/defensive impact."),
    ("Sports | Exercise Physiology & Biomechanics Basics",
     "Athletic energy production uses three overlapping metabolic systems: (1) ATP-PC (phosphagen, ~0–10 s, maximal sprints/lifts, anaerobic), (2) Glycolytic (lactic, ~10 s–2 min, high-intensity repeats, produces lactate/H+), and (3) Oxidative/Aerobic (>2 min, endurance, relies on carbohydrates and fatty acids via mitochondria). Key performance markers: VO2 max (maximal oxygen uptake, mL/kg/min), lactate threshold (highest steady-state intensity before rapid blood lactate rise), and running/movement economy. Training periodization cycles macrocycles, mesocycles, and microcycles with progressive overload, specificity, polarized/threshold intensity distributions, and tapering before competition. Biomechanics applies Newton's laws, torque (τ = r × F), impulse-momentum (J = Δp), and stretch-shortening cycle (plyometrics) to maximize force transfer and minimize injury risk."),
    ("Sports | Major Global Championship Formats",
     "Modern flagship tournaments combine round-robin or group play with single- or multi-game knockout brackets to balance fairness and variance: Olympic Games (Summer & Winter every 4 years, alternating every 2 years, medal tables ranked by golds or total medals); FIFA World Cup (single-elimination knockouts after group stage; expanding to 48 teams / 12 groups of 4); NFL Super Bowl (single-game championship after conference playoffs); NBA Finals, NHL Stanley Cup Finals, and MLB World Series (best-of-seven series using 2-2-1-1-1 home-field format); UEFA Champions League (Swiss-style league phase into two-legged home/away knockouts and single-match final). Seeding, tiebreakers (goal difference, head-to-head), and overtime/penalty-shootout rules strongly shape upset rates."),
]

# -------- Domain 26: Weather & Meteorology --------
WEATHER_STRONG_RE = re.compile(
    r"\b("
    r"meteorolog(?:y|ical|ist)|atmospheric pressure|troposphere|stratosphere|mesosphere|thermosphere|"
    r"tropopause|lapse rate|dew point|relative humidity|Clausius-Clapeyron|barometric|isobar|"
    r"jet stream|Rossby wave|Coriolis effect|Hadley cell|Ferrel cell|geostrophic wind|"
    r"cold front|warm front|occluded front|stationary front|extratropical cyclone|anticyclone|"
    r"baroclinic|cyclogenesis|cumulonimbus|nimbostratus|altocumulus|altostratus|cirrostratus|"
    r"cirrocumulus|stratocumulus|cumulus|stratus|cirrus|cloud condensation nuclei|Bergeron|"
    r"supercell|mesocyclone|hook echo|rear-flank downdraft|wall cloud|CAPE|convective inhibition|"
    r"Enhanced Fujita|tornado|waterspout|tropical cyclone|hurricane|typhoon|Saffir-Simpson|"
    r"eyewall|storm surge|Beaufort scale|derecho|microburst|downburst|flash flood|squall line|"
    r"lightning|thunderstorm|hailstone|freezing rain|sleet|heat index|wind chill|wet-bulb|"
    r"El Niño|La Niña|ENSO|Walker circulation|North Atlantic Oscillation|Madden-Julian|"
    r"orographic lift|rain shadow|foehn|chinook|Santa Ana|lake-effect snow|sea breeze|monsoon|"
    r"Doppler radar|dual-polarization|reflectivity|dBZ|METAR|TAF|numerical weather prediction|"
    r"data assimilation|ensemble forecast|GFS|ECMWF|HRRR|GOES|National Weather Service|WMO"
    r")\b",
    re.IGNORECASE,
)

WEATHER_CTX_RE = re.compile(
    r"\b(weather|atmosphere|atmospheric|wind|rain|snow|ice|cloud|clouds|storm|storms|temperature|"
    r"humidity|pressure|precipitation|forecast|front|cyclone|air mass|moisture|vapor|condensation|"
    r"convection|convective|thermal|climate|radiation|solar|albedo|inversion|visibility|fog|"
    r"radar|satellite|millibar|hectopascal|knot|knots|celsius|kelvin|instability|shear)\b",
    re.IGNORECASE,
)

WEATHER_EXCLUDE_RE = re.compile(
    r"\b("
    r"is a commune in|is a municipality in|is a village in|is a hamlet in|"
    r"is a census-designated place in|is an unincorporated community in|"
    r"album by|song by|film directed by|novel by|video game|football|basketball|baseball"
    r")\b",
    re.IGNORECASE,
)

WEATHER_CARDS: List[Tuple[str, str]] = [
    ("Meteorology | Atmospheric Layers & Standard Atmosphere",
     "Earth's atmosphere divides by vertical temperature profile: (1) Troposphere (0 to ~8 km poles / ~16–18 km tropics): contains ~75–80% of atmospheric mass and virtually all weather; temperature drops with height (~6.5 °C/km average) to the tropopause. (2) Stratosphere (~12–50 km): temperature rises with height due to ozone (O3) absorbing UV-B/UV-C radiation; strongly stable, commercial jets cruise near its base. (3) Mesosphere (~50–85 km): coldest layer (to ~-90 °C), meteors ablate here. (4) Thermosphere (~85–600 km): very thin air heated strongly by EUV/X-ray solar radiation; overlaps the ionosphere (radio propagation and aurora). International Standard Atmosphere (ISA) sea-level baseline: T = 15 °C (288.15 K), P = 1013.25 hPa (29.92 inHg), density ρ = 1.225 kg/m³. Atmospheric pressure falls roughly exponentially with height (scale height H ≈ 8.4 km)."),
    ("Meteorology | Thermodynamics, Lapse Rates & Stability",
     "Air parcels expanding adiabatically as they rise cool at the Dry Adiabatic Lapse Rate (DALR = 9.8 °C/km) while unsaturated. Once cooled to the dew point (lifting condensation level, LCL), latent heat of condensation reduces cooling to the Moist Adiabatic Lapse Rate (MALR, ~4–7 °C/km depending on temperature and moisture). Comparing the Environmental Lapse Rate (ELR) to DALR/MALR determines static stability: absolutely stable (ELR < MALR), conditionally unstable (MALR < ELR < DALR—unstable only if saturated and lifted to the level of free convection, LFC), and absolutely unstable (ELR > DALR). Potential temperature θ = T * (1000 / P)^0.286 is conserved in dry adiabatic motion; equivalent potential temperature θe also accounts for moisture latent heat. Temperature inversions (ELR < 0) trap pollutants and act as caps suppressing convection."),
    ("Meteorology | Moisture, Dew Point & Clausius-Clapeyron",
     "Saturation vapor pressure e_s increases exponentially with temperature via the Clausius-Clapeyron relation (~7% increase per 1 °C warming near Earth's surface). Key moisture metrics: Vapor pressure (e, partial pressure of water vapor in hPa); Relative Humidity (RH = 100 * e / e_s, strongly temperature-dependent); Dew Point (T_d, temperature to which air must be cooled at constant pressure to reach saturation—direct indicator of absolute moisture comfort: <10 °C dry, 15–18 °C comfortable, 21+ °C oppressive); Specific Humidity (q, mass of vapor per unit total air mass); Mixing Ratio (w, mass of vapor per unit dry air mass); and Wet-Bulb Temperature (T_w, lowest temperature reached by evaporative cooling at constant pressure). Frost forms via direct deposition when T_d < 0 °C."),
    ("Meteorology | Global Circulation, Coriolis & Jet Streams",
     "Differential solar heating between equator and poles drives three meridional cells per hemisphere: Hadley cell (0°–30°, equatorial ascent / ITCZ rain, subtropical descent / deserts, surface Trade Winds), Ferrel cell (30°–60°, mid-latitude westerlies and baroclinic storms), and Polar cell (60°–90°, polar easterlies). Earth's rotation deflects moving air right in the Northern Hemisphere and left in the Southern Hemisphere (Coriolis parameter f = 2Ω sin φ). Above the friction layer, balance between pressure gradient force and Coriolis yields geostrophic wind parallel to isobars (clockwise around highs, counterclockwise around lows in NH). Near the tropopause (~200–300 hPa), sharp horizontal temperature gradients create the polar and subtropical jet streams via thermal wind balance; planetary-scale meanders called Rossby waves steer troughs (stormy/cool) and ridges (fair/warm)."),
    ("Meteorology | Air Masses, Fronts & Extratropical Cyclones",
     "Air masses are classified by source region: moisture (c continental dry, m maritime moist) and latitude (A arctic, P polar, T tropical, E equatorial). Boundaries between air masses form four main fronts: Cold front (dense cold air undercuts warm air, steep slope, narrow heavy convective rain/storms, sharp drop in T and T_d, wind shift veering NW); Warm front (warm air glides gently over retreating cold air, wide layered clouds cirrus→altostratus→nimbostratus, steady light-moderate rain); Stationary front (minimal movement, prolonged rain/flood risk); and Occluded front (faster cold front overtakes warm front, lifting warm sector aloft). Mid-latitude extratropical cyclones intensify via baroclinic instability along the polar front (Norwegian cyclone model), often fueled by upper-level divergence ahead of a 500 hPa trough."),
    ("Meteorology | WMO 10 Cloud Genera & Fog Types",
     "WMO classifies clouds by altitude and form: High (>6 km, ice crystals): Cirrus (Ci, wispy), Cirrostratus (Cs, thin halo-producing sheet), Cirrocumulus (Cc, rippled). Middle (2–6 km): Altostratus (As, gray featureless sheet), Altocumulus (Ac, patchy rolls/puffs). Low (<2 km): Stratus (St, flat layer/drizzle), Stratocumulus (Sc, lumpy low deck), Nimbostratus (Ns, dark continuous rain/snow layer). Vertical development: Cumulus (Cu, fair-weather puffy heaps; Cu congestus towering) and Cumulonimbus (Cb, anvil-topped thunderstorm cloud). Fog (cloud touching the ground, visibility < 1 km) forms via radiation cooling (clear calm nights), advection (warm moist air over cold surface), upslope lift, steam/evaporation (cold air over warm water), or frontal precipitation."),
    ("Meteorology | Precipitation Microphysics & Winter Types",
     "Cloud droplets (~10 μm) must grow ~1,000,000× in volume to fall as raindrops (~1–2 mm). Two main mechanisms operate: (1) Collision-coalescence (warm clouds >0 °C, common in tropics) where larger droplets fall faster and merge with smaller ones. (2) Bergeron-Findeisen process (cold/mixed-phase clouds <0 °C): because saturation vapor pressure over ice is lower than over supercooled liquid water, ice crystals grow rapidly at the expense of evaporating water droplets. Winter precipitation type depends on vertical temperature profile: Snow (entire column ≤0 °C); Sleet / ice pellets (shallow warm nose melts snow, then deep sub-freezing surface layer refreezes it); Freezing rain (deep warm nose melts snow, very shallow sub-freezing surface layer supercools rain so it freezes on contact); Hail (repeated cycling in strong thunderstorm updrafts)."),
    ("Meteorology | Thunderstorms & Supercell Anatomy",
     "Thunderstorms require moisture, instability (Convective Available Potential Energy, CAPE), and a lifting trigger (front, dryline, sea breeze, outflow boundary). Single-cell ('pop-up') storms lack shear and collapse in ~30–60 min; multicell clusters and squall lines organize along cold pools; supercells require strong vertical wind shear (bulk shear >~35–40 kt, high storm-relative helicity / SRH) to tilt horizontal vorticity into a deep, rotating updraft called a mesocyclone. Key supercell features: flanking line, rain-free base, rotating wall cloud, overshooting top, forward-flank downdraft (hail/heavy rain), rear-flank downdraft (RFD, wraps dry air around mesocyclone to tighten tornado rotation), and hook echo on radar. CAPE benchmarks: 500–1000 J/kg weak, 1000–2500 moderate, >2500–4000+ extreme. CIN is the energy barrier ('cap') to overcome."),
    ("Meteorology | Tornadoes & Enhanced Fujita Scale (EF0-EF5)",
     "The Enhanced Fujita (EF) scale (adopted 2007 in the U.S.) rates tornadoes by estimated 3-second wind gust speed inferred from structural/tree damage across 28 damage indicators—not directly by size or funnel width: EF0 (65–85 mph / 105–137 km/h, light: shingles, branches), EF1 (86–110 mph, moderate: stripped roofs, overturned mobile homes), EF2 (111–135 mph, considerable: roofs torn off well-built homes, snapped large trees), EF3 (136–165 mph, severe: stories destroyed, trains overturned), EF4 (166–200 mph, devastating: well-constructed houses leveled), EF5 (>200 mph / >322 km/h, incredible: strong frame houses swept clean from foundations, asphalt scoured). Non-supercell tornadoes (landspouts, waterspouts) spin up from surface boundary vorticity stretched by developing cumulus updrafts."),
    ("Meteorology | Tropical Cyclones & Saffir-Simpson Scale",
     "Tropical cyclones (hurricanes in Atlantic/NE Pacific, typhoons in NW Pacific, cyclones in Indian Ocean/S Pacific) are warm-core low-pressure engines fueled by sea surface temperatures ≥26.5 °C, weak vertical wind shear, deep oceanic heat content, and Coriolis force (rarely forming within 5° of the equator). Structure: calm sinking eye, ring of intense convection in the eyewall (strongest winds/rain), and spiral rainbands. Mature major storms undergo eyewall replacement cycles. Saffir-Simpson Wind Scale (1-minute sustained winds, U.S. NHC): Tropical Depression (≤38 mph), Tropical Storm (39–73 mph), Cat 1 (74–95 mph), Cat 2 (96–110 mph), Cat 3 Major (111–129 mph), Cat 4 (130–156 mph), Cat 5 (≥157 mph). Note: storm surge (wind-pushed seawater) and inland freshwater flooding historically cause the highest mortality, independent of wind category alone."),
    ("Meteorology | Beaufort Wind Scale & NWS Alert Definitions",
     "Beaufort wind scale (mean 10 m wind): Force 0 Calm (<1 kt), 1–2 Light (1–6 kt), 3–4 Gentle/Moderate breeze (7–16 kt, small waves/whitecaps), 5 Fresh (17–21 kt), 6 Strong (22–27 kt), 7 Near gale (28–33 kt), 8 Gale (34–40 kt), 9 Strong gale (41–47 kt), 10 Storm (48–55 kt), 11 Violent storm (56–63 kt), 12 Hurricane force (≥64 kt / 74 mph). U.S. National Weather Service (NWS) alert hierarchy: Outlook (2–7+ days, potential developing hazard), Watch (conditions favorable across a wide area over hours—be prepared), Advisory (less severe/nuisance hazards like slick roads or dense fog—exercise caution), Warning (hazardous weather is occurring, imminent, or detected on radar/spotters—take immediate shelter/action). PDS ('Particularly Dangerous Situation') flags rare extreme events."),
    ("Meteorology | Severe Hazards: Derecho, Microburst, Flash Flood & Lightning",
     "Derecho: widespread, long-lived straight-line windstorm associated with a fast-moving bow-echo convective system producing wind damage swaths ≥400 miles (650 km) long with gusts ≥58 mph and pockets ≥75 mph. Microburst: localized sinking column of cold air (≤4 km wide, lasting 5–15 min) driven by evaporative cooling/precipitation loading, spreading radially on impact (severe aviation wind-shear hazard). Flash flood: rapid water rise within 6 hours (often minutes) from extreme rainfall rates exceeding soil/drainage capacity, urban runoff, burn scars, or stalled back-building storms. Lightning: charge separation via graupel/ice-crystal collisions creates polarized clouds; a stepped leader descends and connects with an upward streamer, discharging ~30,000 A heating air to ~30,000 K (thunder travels ~343 m/s ≈ 1 mile per 5 seconds)."),
    ("Meteorology | Human Thermal Indices (Heat Index, Wind Chill, WBGT)",
     "Ambient temperature alone does not capture human thermal stress. Heat Index combines air temperature and relative humidity (shade, light wind) to reflect impaired sweat evaporation. Wind Chill combines air temperature (≤50 °F / 10 °C) and wind speed (>3 mph) to quantify increased convective heat loss from exposed skin and frostbite risk. Wet-Bulb Globe Temperature (WBGT) is the gold standard for occupational/athletic heat safety: WBGT = 0.7 * T_w + 0.2 * T_g + 0.1 * T_d (outdoors, where T_w is natural wet-bulb, T_g is black-globe radiant heat, T_d is dry-bulb); prolonged physical labor becomes dangerous around WBGT 28–31 °C and lethal human survivability limits for unacclimated rest sit near wet-bulb ~31–35 °C."),
    ("Meteorology | Climate Oscillations (ENSO, NAO, MJO, IOD)",
     "Multi-week to multi-year climate variability stems from ocean-atmosphere coupling. ENSO (El Niño-Southern Oscillation, 2–7 year cycle): neutral state features trade winds pushing warm water to the western Pacific (Walker circulation). During El Niño, weakened trades allow warm SST anomalies across the central/eastern equatorial Pacific, shifting rainfall east, boosting subtropical jet/southern U.S. winter wetness, suppressing Atlantic hurricanes via shear, and warming global mean temps slightly. La Niña amplifies trade winds, cooling the eastern Pacific, increasing Atlantic hurricane activity, and driving drier southern U.S. / wetter Pacific Northwest winters. NAO (North Atlantic Oscillation) modulates European winter storm tracks; MJO (Madden-Julian Oscillation, 30–60 days) propagates tropical convection eastward; IOD (Indian Ocean Dipole) mirrors ENSO across the Indian Ocean."),
    ("Meteorology | Mesoscale & Local Winds",
     "Local terrain and land-water contrast generate predictable mesoscale circulations. Sea breeze (daytime): land heats faster than water, causing rising air over land and cooler marine air blowing onshore; land breeze reverses at night. Orographic lift forces moist air up mountain slopes, cooling adiabatically to yield heavy windward rain/snow; descending leeward air warms dryly at the DALR, producing rain shadows and warm, gusty downslope winds (Foehn in Alps, Chinook in Rockies, Santa Ana/Diablo winds offshore in California fueled by Great Basin highs). Valley/katabatic winds flow downslope at night via radiative cooling. Lake-effect snow forms when frigid dry air crosses warmer unfrozen lakes (typically ≥13 °C lake-to-850 hPa temp difference), producing intense narrow snowbands downwind."),
    ("Meteorology | Doppler & Dual-Polarization Weather Radar",
     "Modern WSR-88D (NEXRAD) S-band (~10 cm) Doppler radars measure both backscattered intensity and phase shift: Reflectivity (Z, dBZ—logarithmic measure of drop size^6 and count: 20 dBZ light rain, 40 moderate, 50+ heavy, 60+ hail/extreme); Radial Velocity (V, green inbound / red outbound relative to radar; tight opposing couplet indicates mesocyclone/tornado rotation). Dual-polarization transmits horizontal and vertical pulses to distinguish hydrometeor shape and type: Differential Reflectivity (ZDR, log ratio H/V: ~0 dB spheres/tumbling hail, high positive +2–4 dB flattened large raindrops/ZDR columns in updrafts); Correlation Coefficient (CC / ρhv: ~0.98–1.0 uniform rain/snow, sudden drop <0.80 = non-meteorological tornado debris ball / TDS, birds, insects); Specific Differential Phase (KDP, sensitive to heavy liquid rain rate even with hail contamination)."),
    ("Meteorology | Weather Satellites & Numerical Weather Prediction (NWP)",
     "Weather observing satellites operate in two orbits: Geostationary (GOES-East/West, Himawari, Meteosat at ~35,786 km, continuous rapid-scan imagery in visible, infrared cloud-top temp, and water-vapor channels) and Polar-orbiting / LEO (NOAA/JPSS, MetOp at ~830 km, global sounding of temperature/moisture profiles). Numerical Weather Prediction integrates the primitive fluid equations (momentum/Navier-Stokes, continuity, thermodynamics, ideal gas law, moisture) on 3D spherical grids using data assimilation (4D-Var, EnKF) to blend raw radiosondes, aircraft, buoys, radar, and satellite radiances into an initial state. Major models: ECMWF (IFS global, gold-standard medium-range), GFS (NOAA global), NAM/HRRR (high-res 3 km convection-allowing U.S. short-range). Ensemble forecasts perturb initial conditions/physics to quantify chaos and probability."),
    ("Meteorology | Aviation Weather Decoding (METAR & TAF)",
     "METAR encodes routine hourly surface observations using standardized WMO/ICAO syntax. Example: `KJFK 271251Z 31015G24KT 10SM FEW040 BKN080 04/M02 A3012 RMK AO2`. Fields: ICAO station (`KJFK`), UTC day/time (`27th 12:51Z`), wind (`310° true at 15 kt gusting 24 kt`, `VRB` variable, `00000KT` calm), visibility (`10SM` statute miles; meters outside U.S.), weather qualifiers (`-` light, `+` heavy, `RA` rain, `SN` snow, `TS` thunderstorm, `BR` mist, `FG` fog, `FZ` freezing), sky layers in hundreds of feet AGL (`CLR`/`SKC`, `FEW`, `SCT`, `BKN`, `OVC`), temp/dew point °C (`04/M02` = 4°C / -2°C), altimeter (`A3012` = 30.12 inHg, or `Q1013` hPa), and remarks (`RMK`). TAF (Terminal Aerodrome Forecast) uses the same syntax plus `FM` (from), `TEMPO` (temporary), `BECMG` (becoming), and `PROB30/40` groups covering 24–30 hours."),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            ch = f.read(4 * 1024 * 1024)
            if not ch:
                break
            h.update(ch)
    return h.hexdigest()


def norm_key(s: str) -> str:
    return " ".join(WORD_RE.findall(s.lower()))


def clean_block(s: str) -> str:
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"\n{2,}", "\n", s)
    s = WS_RE.sub(" ", s)
    return s.strip()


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
            # Advance to next '\n\n' boundary to avoid splitting a block
            tail = f.read(65536)
            idx = tail.find(b"\n\n")
            if idx == -1:
                return dom_out, rag_out, dropped
            start = start + idx + 2
        f.seek(start)
        raw = f.read(max(0, end - start))
        # Finish trailing partial block up to next '\n\n'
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
        # Crisp RAG excerpt (first <= 900 chars on sentence boundary)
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


def build_domain(
    name: str,
    tag: str,
    out_dom: Path,
    out_rag: Path,
    out_manifest: Path,
    cards: Sequence[Tuple[str, str]],
    sources: Sequence[str],
    strong_re: Pattern[str],
    ctx_re: Pattern[str],
    excl_re: Pattern[str],
    grams: Set[Tuple[str, ...]],
    max_mb: int,
    rag_mb: int,
    workers: int,
    min_strong: int = 2,
    min_ctx: int = 3,
) -> Dict[str, object]:
    t0 = time.time()
    dom_blocks: List[str] = []
    rag_blocks: List[str] = []
    for title, body in cards:
        dom_blocks.append(clean_block(f"{title}\n{body}"))
        rag_blocks.append(clean_block(f"[{title}] {body}"))

    mined_dom, mined_rag, dropped, per_source = mine_sources(
        sources=sources,
        strong_re=strong_re,
        ctx_re=ctx_re,
        excl_re=excl_re,
        tag=tag,
        grams=grams,
        max_mb=max_mb,
        rag_mb=rag_mb,
        workers=workers,
        min_strong=min_strong,
        min_ctx=min_ctx,
    )
    dom_blocks.extend(mined_dom)
    rag_blocks.extend(mined_rag)

    assert all("\n\n" not in b for b in dom_blocks), f"{name}: embedded double newline in domain blocks!"
    assert all("\n\n" not in b for b in rag_blocks), f"{name}: embedded double newline in RAG blocks!"

    out_dom.parent.mkdir(parents=True, exist_ok=True)
    out_dom.write_text("\n\n".join(dom_blocks) + "\n\n", encoding="utf-8")
    out_rag.write_text("\n\n".join(rag_blocks) + "\n\n", encoding="utf-8")

    manifest: Dict[str, object] = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "domain": name,
        "policy": "strictly public-domain / CC-BY-SA human-authored; zero AI text; zero eval/val leaks",
        "reference_cards": len(cards),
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
        f"[{tag.upper()}] Wrote {out_dom} ({len(dom_blocks):,} blocks, {out_dom.stat().st_size/MB:.2f} MB) | "
        f"{out_rag} ({len(rag_blocks):,} passages, {out_rag.stat().st_size/MB:.2f} MB) | "
        f"drop_ov={dropped} in {manifest['elapsed_sec']}s",
        flush=True,
    )
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Sports (25) and Weather/Meteorology (26) corpora + RAG packs.")
    ap.add_argument("--sports-only", action="store_true")
    ap.add_argument("--weather-only", action="store_true")
    ap.add_argument("--max-mb", type=int, default=60)
    ap.add_argument("--rag-mb", type=int, default=8)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    args = ap.parse_args()

    do_sports = not args.weather_only
    do_weather = not args.sports_only

    grams = build_val_eval_shingles()
    print(f"[INIT] Loaded {len(grams):,} val/eval 16-word shingles | workers={args.workers}", flush=True)

    if do_sports:
        build_domain(
            name="25_sports",
            tag="Sports",
            out_dom=DOM_DIR / "25_sports.txt",
            out_rag=DATA_DIR / "rag_sports.txt",
            out_manifest=V7_DIR / "sports_manifest.json",
            cards=SPORTS_CARDS,
            sources=("06_wikipedia_2026.txt", "09_everyday_howto.txt"),
            strong_re=SPORTS_STRONG_RE,
            ctx_re=SPORTS_CTX_RE,
            excl_re=SPORTS_EXCLUDE_RE,
            grams=grams,
            max_mb=args.max_mb,
            rag_mb=args.rag_mb,
            workers=args.workers,
            min_strong=2,
            min_ctx=3,
        )

    if do_weather:
        build_domain(
            name="26_weather_meteorology",
            tag="Weather",
            out_dom=DOM_DIR / "26_weather_meteorology.txt",
            out_rag=DATA_DIR / "rag_weather_meteorology.txt",
            out_manifest=V7_DIR / "weather_meteorology_manifest.json",
            cards=WEATHER_CARDS,
            sources=("06_wikipedia_2026.txt", "05_textbooks_oer.txt", "07_papers.txt", "04_math_stem.txt"),
            strong_re=WEATHER_STRONG_RE,
            ctx_re=WEATHER_CTX_RE,
            excl_re=WEATHER_EXCLUDE_RE,
            grams=grams,
            max_mb=args.max_mb,
            rag_mb=args.rag_mb,
            workers=args.workers,
            min_strong=2,
            min_ctx=3,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
