# YOLO Video Annotator

Site web local pour annoter des vidéos avec YOLOv8.

## Structure

```
yolo-video-annotator/
├── app.py              # Backend Flask
├── requirements.txt    # Dépendances
├── templates/
│   └── index.html      # Interface web
└── static/
    ├── uploads/        # Vidéos uploadées (temporaire)
    └── outputs/        # Vidéos annotées (_pov)
```

## Installation

```bash
cd /Users/eliasdjemil/yolo-video-annotator

# Créer et activer le venv
python3 -m venv venv
source venv/bin/activate

# Installer les dépendances (si pas déjà fait)
pip install flask ultralytics
```

## Lancement

```bash
cd /Users/eliasdjemil/yolo-video-annotator
source venv/bin/activate
python app.py
```

Ouvrir http://127.0.0.1:5002 dans le navigateur.

## Utilisation

1. Cliquer sur "Choisir une vidéo"
2. Ajuster le seuil de confiance si besoin (défaut: 0.25)
3. Cliquer sur "Lancer"
4. Attendre la fin du traitement
5. Télécharger la vidéo annotée

Le fichier de sortie aura le suffixe `_pov` :
- Entrée : `Scene_1_19.mp4`
- Sortie : `Scene_1_19_pov.mp4`
