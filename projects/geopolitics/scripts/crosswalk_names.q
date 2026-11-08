/ Country names checked by hand, for the sources that give only a name (SIPRI, Laeven & Valencia) and for names that
/ are ambiguous between states. Loaded by build_crosswalk.q. gwno null marks a name that is not a state (a
/ non-state armed group or an organisation in SIPRI's arms register, say), so it's reported as "ignored".

names:([] name:(); gwno:`long$(); note:());
nm1:{[nm;g;note] `names upsert ([] name:enlist nm; gwno:g; note:enlist note);};

/ SIPRI military expenditure
nm1["Congo, DR";490;"SIPRI: Democratic Republic of the Congo"];
nm1["Congo, Republic";484;"SIPRI: Republic of the Congo"];
nm1["Korea, North";731;"SIPRI"];
nm1["Korea, South";732;"SIPRI"];
nm1["Yemen, North";678;"SIPRI: the Yemen Arab Republic, which G&W continue as Yemen"];
nm1["European Union";0N;"SIPRI: an organisation"];

/ SIPRI arms transfers: states under other names
nm1["DR Congo";490;"SIPRI arms"];
nm1["East Germany (GDR)";265;"SIPRI arms"];
nm1["North Yemen";678;"SIPRI arms"];
nm1["Yemen Arab Republic (North Yemen)";678;"SIPRI arms"];
nm1["South Yemen";680;"SIPRI arms"];
nm1["South Vietnam";817;"SIPRI arms"];
nm1["Soviet Union";365;"SIPRI arms; G&W continue it as Russia"];
nm1["Saint Vincent";57;"SIPRI arms"];
/ SIPRI arms transfers: not states (armed groups, rival governments, organisations, territories, unknowns)
{nm1[x;0N;"SIPRI arms: non-state armed group or rival authority"]} each ("Amal (Lebanon)";"ANC (South Africa)";
    "Anti-Castro rebels (Cuba)";"Armas (Guatemala)";"Biafra";"Contras (Nicaragua)";"Darfur rebels (Sudan)";
    "ELF (Ethiopia)";"EPLF (Ethiopia)";"FAN (Chad)";"FMLN (El Salvador)";"FNLA (Angola)";"FRELIMO (Portugal)";
    "GUNT (Chad)";"Haiti rebels";"Hamas (Palestine)";"Hezbollah (Lebanon)";"House of Representatives (Libya)";
    "Houthi rebels (Yemen)";"Indonesia rebels";"Katanga";"Khmer Rouge (Cambodia)";
    "Kurdistan Regional Government (Iraq)";"Lebanon Palestinian rebels";"LF (Lebanon)";"LRA (Uganda)";
    "LTTE (Sri Lanka)";"MNLF (Philippines)";"MPLA (Portugal)";"MTA (Myanmar)";"Mujahedin (Afghanistan)";
    "NLA (Macedonia)";"Northern Alliance (Afghanistan)";"NTC (Libya)";"PAIGC (Portugal)";
    "Palestinian Islamic Jihad (Israel/Palestine)";"Pathet Lao (Laos)";"PKK (Turkiye)";"PLO (Israel)";
    "PRC (Israel/Palestine)";"Provisional IRA (UK)";"RPF (Rwanda)";"RSF (Sudan)";"RUF (Sierra Leone)";
    "SLA (Lebanon)";"SNA (Somalia)";"Southern rebels (Yemen)";"SPLA (Sudan)";"Syria rebels";"UIC (Somalia)";
    "Ukraine Rebels";"UNITA (Angola)";"United Wa State (Myanmar)";"Unknown rebel group";"Viet Cong (South Vietnam)";
    "Viet Minh (France)";"ZAPU (Zimbabwe)");
{nm1[x;0N;"SIPRI arms: an organisation"]} each ("African Union";"NATO";"OSCE";"Regional Security System";"United Nations");
{nm1[x;0N;"SIPRI arms: not a state in G&W"]} each ("Aruba";"Northern Cyprus";"Palestine";"Western Sahara");
{nm1[x;0N;"SIPRI arms: unknown party"]} each ("Unknown recipient(s)";"Unknown supplier(s)");

/ Laeven & Valencia
nm1["China, P.R.";710;"Laeven & Valencia"];
nm1["Congo, Dem. Rep. of";490;"Laeven & Valencia"];
nm1["Congo, Rep. of";484;"Laeven & Valencia"];
nm1["Iran, I.R. of";630;"Laeven & Valencia"];
nm1["Korea";732;"Laeven & Valencia: the Republic of Korea (1997 crisis)"];
nm1["Serbia, Republic of";345;"Laeven & Valencia: the 2000 crisis, in the Federal Republic of Yugoslavia (G&W 345)"];
nm1["Yugoslavia, SFR";345;"Laeven & Valencia"];
nm1["New Caledonia";0N;"Laeven & Valencia: a French territory"];

/ Our World in Data entities without a code
{nm1[x;0N;"Our World in Data: population-weighted aggregate"]} each ("Africa (population-weighted)";
    "Asia (population-weighted)";"Europe (population-weighted)";"North America (population-weighted)";
    "Oceania (population-weighted)";"South America (population-weighted)";"World (population-weighted)");
{nm1[x;0N;"Our World in Data: Palestinian territory, not a state in G&W"]} each ("Palestine/Gaza";"Palestine/West Bank");
