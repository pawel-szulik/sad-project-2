Dla wybranego zestawu danych wykonać rzetelną PCA oraz MDS. Porównać uzyskane wyniki.
W ramach zadania należy przeprowadzić krótką EDA dla wybranego zestawu danych, opisać poszczególne kroki analizy w obu technikach (w szczególności można wybrać więcej niż jedną technikę MDS) i w podsumowaniu opisać zalety i wady obu podejść, jednocześnie próbując porównać uzyskane wyniki.

Na ocenę wpływ będą miały:

    poprawność merytoryczna,
    dokładność i jakość interpretacji,
    poziom trudności mierzony zakresem badania i podejściem do rozwiązania problemu,
    wrażenie estetyczne wynikające ze sposobu opisu, jakości użytych wizualizacji itp.
    samodzielność. 

Sugerowany pipeline (skrót):

    EDA: rozkłady, log-transformacje zmiennych skośnych, macierz korelacji, obsługa braków (np. mediany lub usunięcie Gini).

    Standaryzacja (z-score) — obowiązkowo, bo skale różne.

    PCA: osypisko, wariancja wyjaśniona, ładunki PC1–PC2, biplot, ewentualnie weryfikacja KMO/test Bartletta.

    MDS: co najmniej dwie wersje — metric MDS (cmdscale na odległościach euklidesowych po standaryzacji) oraz non-metric MDS (isoMDS/sammon) na odległościach np. Manhattan lub korelacyjnych. Porównanie stressu i konfiguracji.

    Porównanie: korelacja odległości w przestrzeni PCA vs. MDS (Shepard plot), czy klastry się zgadzają, gdzie metody się rozjeżdżają i dlaczego (liniowość vs. zachowanie rang odległości).

