# ============================================================================
#  Script d'inference : on transforme une image HES en une image IHC virtuelle
#  (coloration CD30 generee par un reseau GAN de type pix2pix).
#
#  Ce script est volontairement ecrit "a plat" (de haut en bas) pour rester
#  simple a lire. La seule "classe" est le reseau de neurones lui-meme :
#  PyTorch oblige a definir le modele comme une classe car le U-Net possede
#  des "connexions de saut" (skip connections) qui demandent une fonction
#  forward personnalisee.
#
#  Pour lancer le script :
#      python inference.py
#
#  Il a besoin de seulement 2 fichiers (deja presents a cote de ce script) :
#      - le poids du modele : best_models/batch-32-scale-1-...-0.0001.pth
#      - l'image d'entree   : c_patch_x10000_y12000_tile_x0_y512_HES.jpg
# ============================================================================

import torch
import torch.nn as nn
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt


# ----------------------------------------------------------------------------
#  1) Les reglages (a modifier ici si besoin)
# ----------------------------------------------------------------------------
CHEMIN_MODELE = "best_models/batch-32-scale-1-lambda-10-width-256-lrg-0.0001-lrd-0.0001.pth"
CHEMIN_IMAGE  = "c_patch_x10000_y12000_tile_x0_y512_HES.jpg"
TAILLE_IMAGE  = 512   # le modele a ete entraine sur des images de 512 x 512


# ----------------------------------------------------------------------------
#  2) Le reseau de neurones : un generateur U-Net (architecture pix2pix)
#
#  Un U-Net est compose de deux parties :
#    - un ENCODEUR (down1 -> down8) qui compresse l'image,
#    - un DECODEUR (up1 -> up7 + final) qui la reconstruit.
#  Les "connexions de saut" (torch.cat) relient l'encodeur au decodeur pour
#  conserver les details fins de l'image.
# ----------------------------------------------------------------------------
class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        # Nombre de filtres pour chaque couche (scale = 1, donc valeurs brutes).
        f = [64, 128, 256, 512, 512, 512, 512, 512]

        # --- Encodeur : reduit la taille de l'image couche apres couche ---
        self.down1 = self._downsample(3, f[0], batchnorm=False)
        self.down2 = self._downsample(f[0], f[1])
        self.down3 = self._downsample(f[1], f[2])
        self.down4 = self._downsample(f[2], f[3])
        self.down5 = self._downsample(f[3], f[4])
        self.down6 = self._downsample(f[4], f[5])
        self.down7 = self._downsample(f[5], f[6])
        self.down8 = self._downsample(f[6], f[7])

        # --- Decodeur : reconstruit l'image couche apres couche ---
        self.up1 = self._upsample(f[7], f[6], dropout=True)
        self.up2 = self._upsample(f[6] * 2, f[5], dropout=True)
        self.up3 = self._upsample(f[5] * 2, f[4], dropout=True)
        self.up4 = self._upsample(f[4] * 2, f[3])
        self.up5 = self._upsample(f[3] * 2, f[2])
        self.up6 = self._upsample(f[2] * 2, f[1])
        self.up7 = self._upsample(f[1] * 2, f[0])

        # Derniere couche : produit l'image de sortie en 3 canaux (RVB).
        # Tanh ramene les valeurs entre -1 et 1.
        self.final = nn.Sequential(
            nn.ConvTranspose2d(f[0] * 2, 3, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),
        )

    # Une couche de l'encodeur (divise la taille par 2)
    def _downsample(self, entree, sortie, batchnorm=True):
        couches = [nn.Conv2d(entree, sortie, 4, stride=2, padding=1, bias=False)]
        if batchnorm:
            couches.append(nn.BatchNorm2d(sortie))
        couches.append(nn.LeakyReLU(0.2, inplace=True))
        return nn.Sequential(*couches)

    # Une couche du decodeur (multiplie la taille par 2)
    def _upsample(self, entree, sortie, dropout=False):
        couches = [
            nn.ConvTranspose2d(entree, sortie, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(sortie),
        ]
        if dropout:
            couches.append(nn.Dropout(0.5))
        couches.append(nn.ReLU(inplace=True))
        return nn.Sequential(*couches)

    # Le chemin que suit l'image dans le reseau
    def forward(self, x):
        # On passe dans l'encodeur en gardant chaque resultat intermediaire.
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        d5 = self.down5(d4)
        d6 = self.down6(d5)
        d7 = self.down7(d6)
        d8 = self.down8(d7)

        # On remonte dans le decodeur, en reconnectant (torch.cat) les couches
        # de l'encodeur : ce sont les fameuses connexions de saut.
        u1 = self.up1(d8)
        u2 = self.up2(torch.cat([u1, d7], dim=1))
        u3 = self.up3(torch.cat([u2, d6], dim=1))
        u4 = self.up4(torch.cat([u3, d5], dim=1))
        u5 = self.up5(torch.cat([u4, d4], dim=1))
        u6 = self.up6(torch.cat([u5, d3], dim=1))
        u7 = self.up7(torch.cat([u6, d2], dim=1))
        return self.final(torch.cat([u7, d1], dim=1))


# ----------------------------------------------------------------------------
#  3) On charge le modele et ses poids entraines
# ----------------------------------------------------------------------------
# On utilise le GPU s'il est disponible, sinon le processeur (CPU).
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Calcul effectue sur :", device)

# On cree le reseau, puis on charge les poids enregistres pendant l'entrainement.
modele = Generator().to(device)
checkpoint = torch.load(CHEMIN_MODELE, map_location=device)
modele.load_state_dict(checkpoint["generator"])  # les poids sont sous la cle "generator"
modele.eval()  # mode "evaluation" : on ne fait que predire, pas d'apprentissage


# ----------------------------------------------------------------------------
#  4) On prepare l'image d'entree (HES)
# ----------------------------------------------------------------------------
# Ouverture de l'image et conversion en RVB (3 canaux de couleur).
image_pil = Image.open(CHEMIN_IMAGE).convert("RGB").resize((TAILLE_IMAGE, TAILLE_IMAGE))

# Conversion en tableau de nombres entre 0 et 1.
image_np = np.asarray(image_pil, dtype=np.float32) / 255.0

# On normalise entre -1 et 1 (comme pendant l'entrainement du modele).
image_np = (image_np - 0.5) / 0.5

# PyTorch attend le format (lot, canaux, hauteur, largeur).
# On passe donc de (H, L, 3) a (1, 3, H, L).
image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0).to(device)


# ----------------------------------------------------------------------------
#  5) Inference : on demande au modele de generer l'image IHC virtuelle
# ----------------------------------------------------------------------------
with torch.no_grad():  # pas de calcul de gradients : plus rapide, moins de memoire
    sortie_tensor = modele(image_tensor)

# On repasse de l'intervalle [-1, 1] a [0, 1] pour pouvoir afficher l'image.
sortie_tensor = (sortie_tensor + 1) / 2
sortie_tensor = sortie_tensor.clamp(0, 1)

# Reconversion en image classique (H, L, 3) sous forme de tableau numpy.
image_generee = sortie_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()


# ----------------------------------------------------------------------------
#  6) Affichage du resultat avec matplotlib
# ----------------------------------------------------------------------------
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.title("Entree : HES")
plt.imshow(image_pil)
plt.axis("off")

plt.subplot(1, 2, 2)
plt.title("Sortie : IHC virtuelle (CD30)")
plt.imshow(image_generee)
plt.axis("off")

plt.tight_layout()
plt.show()
