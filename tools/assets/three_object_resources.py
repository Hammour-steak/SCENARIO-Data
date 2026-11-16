"""List the resource files a three-object scene uses."""
from pathlib import Path
from tools.core.schema import schema_value


def resource_snapshot(root: Path, metadata: dict) -> dict:
    files=set();directories={}
    def visit(value):
        if isinstance(value,list):
            for item in value:visit(item)
        elif isinstance(value,dict):
            if isinstance(value.get('path'),str):
                path=root/value['path']
                if path.is_dir():
                    children=sorted(p for p in path.rglob('*') if p.is_file())
                    directories[str(path)]=[str(p.relative_to(path)) for p in children]
                    files.update(str(child) for child in children)
                elif path.is_file():files.add(str(path))
                else:raise FileNotFoundError(path)
            for child in value.values():
                if isinstance(child,(dict,list)):visit(child)
    schema=schema_value(metadata.get('schema_version'))
    if schema=='scenario_billiards_three_object_scene':
        visit(metadata['render']['environment'])
        for obj in metadata['simulation']['objects']:visit(obj['visual_profile'])
        visit(metadata['physics']['static_support_binding'])
        visit(metadata['composition_rules'])
    elif schema=='scenario_passive_pinball_three_object_scene':
        visit(metadata['render']['environment'])
        for obj in metadata['simulation']['objects']:visit(obj['visual_profile'])
        visit(metadata['physics']['backend_config'])
    elif schema=='scenario_marble_run_three_object_scene':
        visit(metadata['render']['environment'])
        for obj in metadata['simulation']['objects']:visit(obj['visual_profile'])
        visit(metadata['physics']['backend_config'])
        for component in metadata['physics']['fixture']['mesh_components']:
            visit(component['collision'])
            visit({'path':component['source_path']})
        source=metadata['source']
        for item in source['files']:
            visit({'path':str(Path(source['local_root'])/item['path'])})
    else:
        visit(metadata['appearance'])
        for obj in metadata['simulation']['objects']:visit(obj['visual_profile'])
        visit(metadata['simulation']['support'].get('exact_static_binding',{}))
        visit(metadata.get('environment_binding',{}).get('visual_objects',[]))
    return {'schema_version':'scenario_three_object_visual_resources','files':sorted(files),'directories':directories}
