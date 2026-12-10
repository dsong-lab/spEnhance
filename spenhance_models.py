from importlib import import_module
__all__ = ['spEnhance', 'spEnhanceProteinMeta', 'spEnhanceRnaAtac', 'spEnhanceIsoform', 'spEnhanceCellType']
_MODULES = {'spEnhance': 'spenhance_model', 'spEnhanceProteinMeta': 'spenhance_multimodal_model', 'spEnhanceRnaAtac': 'spenhance_rna_atac_model', 'spEnhanceIsoform': 'spenhance_isoform_model', 'spEnhanceCellType': 'spenhance_celltype_model'}

def __getattr__(name):
    if name not in _MODULES:
        raise AttributeError(name)
    return getattr(import_module(_MODULES[name]), name)
