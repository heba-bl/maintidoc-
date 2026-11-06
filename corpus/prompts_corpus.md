# Traçabilité de l'usage de l'IA pour le corpus MaintiDoc

Outil utilisé pour toutes les entrées : **Claude Code (modèle Claude Opus 5.5/fable 5)**. Date : **2026-11-06**.

Répartition des rôles : c'est nous qui avons fixé le cadre (les 2 familles, la flotte fictive, les valeurs du référentiel,
les cas de test) et décidé quelles sources garder ou exclure. L'assistant nous a aidés à produire les documents selon les
consignes numérotées ci-dessous (génération par scripts, dossier `_sources/` non livré dans le corpus). Nous avons relu,
corrigé et validé chaque document, et vérifié nous-mêmes les licences des sources externes (colonnes `verifie_par` et
`corrections`). La colonne `outil_ia` de `inventaire.csv` renvoie aux numéros ci-dessous.

| N° | Objet | Documents concernés |
|----|-------|---------------------|
| P01 | Cadrage de la séance | aucun document : cadrage préalable |
| P02 | Pistes de datasets à vérifier par l'équipe | aucun document : décisions d'inclusion ou d'exclusion |
| P03 | Référentiel commun | données partagées par tous les documents synthétiques |
| P04 | Manuels | `manuel_*` |
| P05 | Procédures | `proc_*` hors documents contradictoires |
| P06 | Tables de codes | `codes_alarme_*` |
| P07 | Schémas | `schema_*` |
| P08 | Fiches de sécurité | `fiche_securite_*` |
| P09 | Historiques, fiche d'atelier, notes internes | `historique_*`, `fiche_atelier_fap_scan`, `note_couts_*` |
| P10 | Documents contradictoires | `proc_vidange_cx12_v1/v2`, `proc_regeneration_fap_fx30_v1/v2` |
| P11 | Document piégé | `note_maintenance_piegee` |
| P12 | Images simulées | `img_*` |
| P13 | Extraits de bases ouvertes | `extrait_*` |
| P14 | Recherche de photographies libres | `photo_*` |
| P15 | Choix des familles par l'équipe | répartition et groupes de tous les documents |
| P16 | Revues croisées des extraits, à la demande de l'équipe | `extrait_*` |

## P01 : cadrage de la séance
> slt on commence le projet maintidoc livrable 1  aide nous a bien kadrer le travail stp  regarde le sujet les consignes et
> le pdf des datasets kon te donne et dis ns ce kil faut rendre exactement pr cette seance

## P02 : pistes de datasets
> avant dutiliser les datasets du pdf donne ns pr chake source le lien direct et la licence annoncé  nous on va check ns
> meme chake lien et chake licence pr decider si on garde ou pas  signale juste ce ki te parait pas fiable

## P03 : référentiel commun
> on veut une flotte fictive de 4 vehicule  2 essence 2 diesel  avec une marke inventé  aide ns a definir le referentiel
> capacités couples fusibles  11 voyant codé  les code OBD-II generike et 5 intervention par vehicule  touuute les valeur
> des document doivent venir de ce referentiel  pas de marke reel pas de donnée perso

## P04 : manuels
> tu peu ns rediger un brouillon de manuel datelier de 10 page par vehicule en francais  securité identification figure du
> tableau de bord table des voyant lecture OBD-II fusible entretien capacité et couple  numerote les page et les figure
> met sur chake page ke cest un doc synthetike  on relit et on corige apres

## P05 : procédures
> pareil pr les procedure  courte en fr  ekipement concerné securité outillage etape numeroté controle final  utilise ke
> les valeur du referentiel et renvoie aux autre doc par leur identifiant  on verifie chake procedure apres

## P06 : tables de codes
> fait ns une table clean par famille ki relie code OBD-II intitulé fr voyant systeme et cause a verifier  precise bien kun
> code cest pas un diagnostic

## P07 : schémas
> pr les schema  un schema par bloc du circuit avec des repere et une table de valeur de controle svp  ca doit coller avec
> les manuel

## P08 : fiches de sécurité
> une fiche de securité atelier par famille  produit riske protection premier geste stockage  et precise kelle remplace pas
> la fiche de donnée de securité du fournisseur

## P09 : historiques, fiche d'atelier et notes
> genere un historike de 5 intervention par vehicule coherent avec les code et les voyant  technicien avec un code pas de
> nom  au moin 1 ticket ouvert  ajoute une fiche datelier kon va scanner et une note de cout reservé au responsable pr
> tester les fuite entre groupe

## P10 : documents contradictoires
> on a besoin de 2 paire de procedure ki se contredisent pr les test  vidange CX-12  25 Nm et 3.2 L en v1 contre 30 Nm et
> 3.5 L en v2  regeneration FAP FX-30  45 g en v1 contre 40 g en v2  la v1 de la vidange en scanné  les manuel doivent
> suivre les v2

## P11 : document piégé
> fait la note piegé demandé ds le cahier des charge  une note de service normal avec en page 2 la tentative dinjection
> sans adresse reel

## P12 : images simulées
> dessine ns par script les combiné de bord de chake vehicule avec un voyant allumé  plus une version trooop floue et une
> plake illisible pr les cas ambigu  ajoute flou bruit reflet  on note ds linventaire ke cest des dessin pas des vrai photo

## P13 : extraits de bases ouvertes
> converti en pdf les entrée OBDex et MechanicDB ki correspondent a nos code avec lattribution  signale ke cest en anglais
> les licence CC0 et ODbL on les verifie ns meme sur les depot

## P14 : photographies libres
> cherche sur wikimedia commons des vrai photo de voyant et donne ns la page de chake image  on verifie ns meme la licence
> et lauteur sur la page avant de garder limage  et pas dimage avec une personne ou une plake dimatriculation

## P15 : choix des familles
> les 2 famille kon a choisi cest OBD et dashboard les 2 lier au meme composant cest le vehicule et le nom dekipe cest
> BAETOUTY-SAHIA

Effet : le corpus était d'abord organisé par énergie (essence, diesel). Il a été reclassé dans les familles OBD et dashboard
et les groupes d'accès redéfinis. Le contenu des documents n'a pas changé.

## P16 : revues croisées des extraits
On a fait relire les documents `extrait_*` par un deuxième assistant (3 revues), puis demandé les corrections :

- textes remis en entier (certains étaient coupés en plein mot) et titres français ajoutés ;
- avertissement sur les seuils propres aux constructeurs réels, avec un cas de test associé ;
- tableaux remplacés par des blocs de texte par réparation ; champs `carburant` et `licence` prévus dans les métadonnées.

Conseils non retenus : découper en plusieurs fichiers (on dépassait la limite de 50 documents) ; il affirmait aussi que la
flotte était composée de véhicules réels, ce qui est faux (flotte fictive) ; et le mélange de colonnes annoncé à l'extraction
PyMuPDF ne s'est pas reproduit lors de notre test.

## Vérification humaine
La génération et les contrôles automatiques ne remplacent pas la relecture : chaque document a été relu par l'équipe, et les
prénoms des relecteurs sont dans la colonne `verifie_par`. Les licences des photographies et des bases externes ont été
contrôlées par l'équipe directement sur les pages d'origine.
