"""Citation names used in the drafts -> BibTeX keys in thesis/manuscript/reference.bib.

The drafts cite loosely, e.g. "[Ikehata 2023]". Add a line here (and the entry in
reference.bib) the first time a new work is cited; md2tex.py warns about any
bracketed citation it does not find here.
"""
CITE = {
    'Shi et al., DiLiGenT; Main dataset from the DiLiGenT website':
        'shi2016diligent,shi2019diligent,diligentsite',
    'Shi et al. 2016': 'shi2016diligent',
    'Shi et al. 2019': 'shi2019diligent',
    'Ikehata 2023': 'ikehata2023sdmunips',
    'Ikehata 2023, code': 'ikehata2023code',
    'Liu 2022': 'liu2022convnext',
    'MMSegmentation 2020': 'mmseg2020',
    'Xiao 2018': 'xiao2018upernet',
    'Zhao 2017': 'zhao2017pspnet',
    'Lin 2017': 'lin2017fpn',
    'Lee 2019': 'lee2019settransformer',
    'Wu 2018': 'wu2018groupnorm',
    'Loshchilov 2019': 'loshchilov2019adamw',
    'Hu 2024': 'hu2024minicpm',
    'Hoffmann 2022': 'hoffmann2022chinchilla',
    'Finder 2024': 'finder2024wtconv',
    'Shrivastava 2016': 'shrivastava2016ohem',
    'Kirillov 2020': 'kirillov2020pointrend',
    'Kish 1965': 'kish1965survey',
    'Katharopoulos 2018': 'katharopoulos2018notall',
    'Xia 2022': 'xia2022dat',
    'Zhu 2021': 'zhu2021deformabledetr',
    'Hatamizadeh 2024': 'hatamizadeh2024fastervit',
    'Jaegle 2022': 'jaegle2022perceiverio',
}
