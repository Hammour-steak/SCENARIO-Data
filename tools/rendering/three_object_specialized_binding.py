"""Mark three-object fixture metadata for the shared sphere renderer."""


def bind_render_implementation(metadata):
    metadata['render']['evidence_contract']='scenario_specialized_render_evidence'
