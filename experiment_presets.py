"""Main experiment options from the original project guide."""


DATASETS = {"acm": "acm", "blogcatalog": "BlogCatalog", "citeseer": "citeseer",
            "flickr": "flickr", "uai": "uai"}
LABELRATES = (20, 40, 60)

MAIN_EXPERIMENTS = {
    ('acm', 20): (
        '--model clean_emfg --mf-graphs full --mf-fusion node_attention --mf-share-encoder 1 '
        '--view-heads 2 --view-head-merge mean'
    ),
    ('acm', 40): (
        '--model clean_emfg --mf-graphs full --mf-fusion node_attention --mf-share-encoder 1 '
        '--view-heads 4 --view-head-merge mean --topo-dropedge-p 0.10'
    ),
    ('acm', 60): (
        '--model clean_emfg --mf-graphs full --mf-fusion node_attention --mf-share-encoder 1 '
        '--view-heads 8 --view-head-merge mean'
    ),
    ('blogcatalog', 20): (
        '--model clean_emfg_feat_depth --mf-graphs full --mf-fusion node_attention '
        '--mf-share-encoder 1 --view-heads 8 --view-head-merge mean --feat-depth-k 3 '
        '--feat-depth-fusion node_attention'
    ),
    ('blogcatalog', 40): (
        '--model clean_emfg_feat_depth --mf-graphs full --mf-fusion node_attention '
        '--mf-share-encoder 1 --view-heads 8 --view-head-merge mean --feat-depth-k 5 '
        '--feat-depth-fusion node_attention'
    ),
    ('blogcatalog', 60): (
        '--model clean_emfg_feat_depth --mf-graphs full --mf-fusion node_attention '
        '--mf-share-encoder 1 --view-heads 8 --view-head-merge mean --feat-depth-k 2 '
        '--feat-depth-fusion node_attention --topo-dropedge-p 0.03'
    ),
    ('citeseer', 20): (
        '--model clean_emfg_viewfloor --mf-graphs c5,c7,c9 --mf-fusion node_attention '
        '--mf-share-encoder 1 --view-heads 8 --view-head-merge mean '
        '--view-floor-type feature_biased --view-floor-eps 0.15 --topo-dropedge-p 0.05'
    ),
    ('citeseer', 40): (
        '--model clean_emfg_feat_depth_viewfloor --mf-graphs e3,e5,e7 '
        '--mf-fusion node_attention --mf-share-encoder 1 --view-heads 4 --view-head-merge mean '
        '--feat-depth-k 2 --feat-depth-fusion node_attention --view-floor-type custom_q '
        '--view-floor-q-feature 0.6 --view-floor-q-common 0.4 --view-floor-eps 0.09'
    ),
    ('citeseer', 60): (
        '--model clean_emfg --mf-graphs c5,c7,e2,e3 --mf-fusion node_attention '
        '--mf-share-encoder 1 --view-heads 4 --view-head-merge mean'
    ),
    ('flickr', 20): (
        '--model clean_emfg_feat_depth --mf-graphs c2,c3,c5,c7,c9 --mf-fusion node_attention '
        '--mf-share-encoder 1 --view-heads 4 --view-head-merge mean --feat-depth-k 3 '
        '--feat-depth-fusion node_attention'
    ),
    ('flickr', 40): (
        '--model clean_emfg_feat_depth_topo_res --mf-graphs c2,c3,c5,c7,c9,c11 '
        '--mf-fusion node_attention --mf-share-encoder 1 --view-heads 2 --view-head-merge mean '
        '--feat-depth-k 1 --feat-depth-fusion node_attention --topology-residual-lambda 0.14 '
        '--topology-residual 1'
    ),
    ('flickr', 60): (
        '--model clean_emfg_feat_depth --mf-graphs c2,c3,c5,c7,c9 --mf-fusion node_attention '
        '--mf-share-encoder 1 --view-heads 2 --view-head-merge mean --feat-depth-k 3 '
        '--feat-depth-fusion node_attention'
    ),
    ('uai', 20): (
        '--model clean_emfg_feat_depth --mf-graphs full --mf-fusion node_attention '
        '--mf-share-encoder 1 --view-heads 8 --view-head-merge mean --feat-depth-k 2 '
        '--feat-depth-fusion node_attention'
    ),
    ('uai', 40): (
        '--model clean_emfg_feat_depth --mf-graphs full --mf-fusion node_attention '
        '--mf-share-encoder 1 --view-heads 4 --view-head-merge mean --feat-depth-k 2 '
        '--feat-depth-fusion node_attention --topo-dropedge-p 0.05'
    ),
    ('uai', 60): (
        '--model clean_emfg_feat_depth --mf-graphs full --mf-fusion node_attention '
        '--mf-share-encoder 1 --view-heads 4 --view-head-merge mean --feat-depth-k 2 '
        '--feat-depth-fusion node_attention --topo-dropedge-p 0.03'
    ),
}
