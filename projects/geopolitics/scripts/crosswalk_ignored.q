/ Codes in the sources that are not states, reviewed by hand from the crosswalk report: aggregates, territories and
/ the like. Loaded by build_crosswalk.q; each becomes a crosswalk row with no gwno, so it's reported as "ignored".

ignored:([] kind:`symbol$(); code:`symbol$(); note:());
ig:{[k;codes;note] `ignored upsert ([] kind:k; code:(),codes; note:count[(),codes]#enlist note);};

/ World Bank aggregates (regions, income groups, lending groups) and the blank code of its "not classified" rows
ig[`iso3;`$"";"World Bank: no code"];
ig[`iso3;`AFE`AFW`ARB`CEB`CSS`EAP`EAR`EAS`ECA`ECS`EMU`EUU`FCV`HPC`IBD`IBT`IDA`IDB`IDX`LAC`LCN`LDC`LMY`LTE`MEA`MIC`MNA`NAC`OED`OSS`PRE`PSS`PST`SAS`SSA`SSF`SST`TEA`TEC`TLA`TMN`TSA`TSS`WLD;"World Bank aggregate"];
/ Our World in Data continents and world
ig[`iso3;`OWID_AFR`OWID_ASI`OWID_EUR`OWID_NAM`OWID_OCE`OWID_SAM`OWID_WRL;"Our World in Data aggregate"];
/ IMF partner groups (world, regions, "not specified")
ig[`iso3;`G001`G080`G092`G110`G163`G200`G205`G400`G505`G603`G903`G998`GX170`GX405`GX440`GX605`GX901;"IMF country group"];
ig[`iso3;`TX126`TX198`TX399`TX489`TX554`TX598`TX799`TX884`TX898`TX899`TX910;"IMF: other or unspecified partners in a region"];
/ BACI groupings
ig[`iso3;`R20;"BACI: Europe EFTA, not elsewhere specified"];
ig[`iso3;`ZA1;"BACI: Southern African Customs Union reporting jointly, 1995-1999 (P1.3 must handle its members)"];
ig[`iso3;`PUS;"BACI: US Miscellaneous Pacific Islands"];
/ territories and dependencies: not independent states in G&W
ig[`iso3;`ABW`AIA`ANT`ASM`ATF`BES`BLM`BMU`CCK`CHI`COK`CUW`CXR`CYM`FLK`FRO`GIB`GRL`GUM`IMN`IOT`MAF`MNP`MSR`MYT`NCL`NFK`NIU`PCN`PRI`PYF`SHN`SPM`SXM`TCA`TKL`VGB`VIR`WLF;
    "territory or dependency, not a G&W state"];
ig[`iso3;`HKG`MAC;"Hong Kong and Macao: territories (Chinese since 1997 and 1999); their trade is not China's in these sources"];
ig[`iso3;`PSE`WBG;"Palestine: not a state in G&W"];
ig[`iso3;`OWID_SML;"Somaliland: not a state in G&W"];
ig[`iso3;`VAT;"Holy See: not in G&W's lists"];
/ UCDP
ig[`gw;`751;"Hyderabad, 1947-1948: not in G&W's lists"];
