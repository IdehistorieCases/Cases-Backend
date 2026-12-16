"""Editorial guidance for the reviewed Paris negotiation scenario.

This guidance supplies possible approaches for the narrator. It never writes
game state, historical evidence, or commitments.
"""
from __future__ import annotations


def negotiation_editorial_guidance(slug: str, version: str, *, opening: bool = False) -> str:
    """Return guidance only for the matching pinned scenario."""
    if slug != "versailles-1919" or version not in {"3.1-negotiation-ai", "3.3-learning-ai"}:
        return ""

    common = """

Sproglig og spilfaglig vejledning til Paris-forhandlingen:
Skriv naturligt dansk med korte, konkrete replikker. Lad delegationerne svare på det
vilkår eller spørgsmål, rådgiveren faktisk fremsætter. Undgå højtidelige taler, generel
ros og gentagne opsummeringer. Brug almindelige ord, og nævn den konkrete omkostning
eller indvending. Replikkerne er opdigtet dialog i simulationen.
Frankrigs delegation lægger vægt på sikkerhed og genopbygning og kan spørge til
varighed, kontrol og hvem der betaler. Kinas delegation lægger vægt på
suverænitet og reel indflydelse og kan spørge, hvem der får ordet og hvem der afgør sagen.
Lad den britiske rådgiver afveje hensyn og anbefale et vilkår. Delegationernes svar
kan acceptere foreløbigt, stille et konkret modvilkår, afvise eller afvente. Opfind ikke
underskrifter, mandat, historiske citater eller nye kilder.
"""
    if version == "3.3-learning-ai":
        common += """
Spilvejledning til læringsudgaven:
Giv hver delegation en tydelig, saglig stemme. Frankrig kan udfordre et vilkår ud fra
sikkerhed og genopbygning. Kina kan udfordre, hvem der bliver hørt, og hvordan indflydelse
fordeles. Lad dem også stille konkrete spørgsmål og skifte fokus, når vilkårene ændres.
Undgå at gøre delegationerne ens eller at fremstille dem som enige internt.
Vis én ny oplysning eller konsekvens pr. svar, når spillerens handling giver grund til det.
Knyt konsekvensen til et tidligere vilkår. Undgå gentagne opsummeringer og standardsvar.
Giv et kort næste spørgsmål med et reelt valg og en tydelig afvejning. Et spørgsmål fra
spilleren kan åbne ny information uden at være en aftale. Bevar spillerens frihed til at
foreslå en anden løsning. Baggrundskort er forfattertekst. Gengiv aldrig opdigtet dialog
som historiske citater, og opfind ikke dokumenterede resultater eller kilder.
"""
    if opening and version == "3.3-learning-ai":
        return common + """
Åbn med én konkret uenighed og et spørgsmål, spilleren kan tage stilling til.
Spilleren har endnu ikke foreslået, accepteret eller besluttet noget. Lad eventuelle
forslag komme fra en delegation, eller præsenter dem som åbne muligheder. Giv ikke
spilleren handlinger eller replikker på forhånd. Hold teksten kort og konkret.
Undgå tekniske oplysninger om kildestatus i dialogen. Baggrundskortene viser kilderne.
"""
    if opening:
        return common + """
Åbn ved forhandlingsbordet med en kort, konkret uenighed. Gør det klart, at spilleren
er en fiktiv rådgiver med rådgivende mandat. Peg på sikkerhed, genopbygning og
repræsentation som mulige spørgsmål uden at afgøre dem. Giv spilleren ét forståeligt
første skridt, eksempelvis at anbefale en tidsbegrænset garanti og forklare prisen.
Undgå at lægge ord i munden på spilleren eller fremstille et forslag som vedtaget.
"""
    return common + """
Brug de aktuelle forhandlingspunkter og tidligere svar til at vise, hvad der faktisk
har flyttet sig. Ved sikkerhed kan en tidsgrænse eller kontrol mindske risikoen, men
svække garantien. Ved erstatning kan en betalingsplan lette genopretning, men forsinke
midler til genopbygning. Ved Shandong kan en høring give Kina taletid uden at afgøre
spørgsmålet om suverænitet. Dette er mulige spilforslag, ikke historiske resultater.
Vælg kun en af disse muligheder, hvis den passer til spillerens handling. Spørgsmål,
gentagelser og hypotetiske muligheder ændrer ikke et tidligere vilkår. Ved et sidespor
skal du kort anerkende det og føre spilleren tilbage til den aktuelle uenighed uden at
opfinde en aftale. Foreslå kun næste skridt, som rådgiveren faktisk kan tage.
"""
