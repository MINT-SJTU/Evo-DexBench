from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from dex_benchmark.sim.scenes.layouts.spec import LayoutLightingSpec


@dataclass(frozen=True)
class LoadedSubSceneLighting:
    """Handles to the layout lights instantiated in one ManiSkill sub-scene."""

    point_lights: tuple[Any, ...]
    spot_lights: tuple[Any, ...]
    directional_lights: tuple[Any, ...]


def load_layout_lighting(
    scene: Any,
    lighting_spec: LayoutLightingSpec,
    *,
    force_point_light_shadows: bool = False,
) -> tuple[LoadedSubSceneLighting, ...] | None:
    """Instantiate one layout's declared lighting in a ManiSkill scene."""

    sub_scenes = tuple(getattr(scene, "sub_scenes", ()))
    if sub_scenes and not (
        len(sub_scenes) > 1 and bool(getattr(scene, "parallel_in_single_scene", False))
    ):
        return load_layout_lighting_batch(
            scene,
            tuple(lighting_spec for _ in sub_scenes),
            force_point_light_shadows=force_point_light_shadows,
        )

    scene.set_ambient_light(list(lighting_spec.ambient_rgb))
    for point_light in lighting_spec.point_lights:
        scene.add_point_light(
            position=list(point_light.position_xyz),
            color=list(point_light.color_rgb),
            shadow=point_light.shadow or force_point_light_shadows,
            shadow_near=point_light.shadow_near,
            shadow_far=point_light.shadow_far,
            shadow_map_size=point_light.shadow_map_size,
        )
    for spot_light in lighting_spec.spot_lights:
        scene.add_spot_light(
            position=list(spot_light.position_xyz),
            direction=list(spot_light.direction_xyz),
            inner_fov=spot_light.inner_fov_rad,
            outer_fov=spot_light.outer_fov_rad,
            color=list(spot_light.color_rgb),
            shadow=spot_light.shadow,
            shadow_near=spot_light.shadow_near,
            shadow_far=spot_light.shadow_far,
            shadow_map_size=spot_light.shadow_map_size,
        )
    for directional_light in lighting_spec.directional_lights:
        scene.add_directional_light(
            direction=list(directional_light.direction_xyz),
            color=list(directional_light.color_rgb),
            position=list(directional_light.position_xyz),
            shadow=directional_light.shadow,
            shadow_scale=directional_light.shadow_scale,
            shadow_near=directional_light.shadow_near,
            shadow_far=directional_light.shadow_far,
            shadow_map_size=directional_light.shadow_map_size,
        )
    return None


def _capture_added_light(
    sub_scene: Any,
    render_system: Any,
    previous_entity_count: int,
    previous_light_count: int,
    returned: Any,
) -> Any:
    """Return the light component created by a ManiSkillScene add_*_light call."""

    if returned is not None:
        return returned
    entities = tuple(getattr(sub_scene, "entities", ()))
    if len(entities) > previous_entity_count:
        for component in getattr(entities[-1], "components", ()):
            if hasattr(component, "color"):
                return component
    lights = tuple(getattr(render_system, "lights", ()))
    if len(lights) > previous_light_count:
        return lights[-1]
    raise RuntimeError(
        "Adding a layout light did not return or register a light component."
    )


def load_layout_lighting_batch(
    scene: Any,
    lighting_specs: Sequence[LayoutLightingSpec],
    *,
    force_point_light_shadows: bool = False,
) -> tuple[LoadedSubSceneLighting, ...]:
    """Load one lighting spec per ManiSkill sub-scene and return component handles."""

    if not lighting_specs:
        raise ValueError("lighting_specs must contain at least one spec.")
    sub_scenes = tuple(getattr(scene, "sub_scenes", ()))
    if len(sub_scenes) != len(lighting_specs):
        raise ValueError(
            "Per-environment lighting count must match the ManiSkill sub-scenes; "
            f"got {len(lighting_specs)} specs and {len(sub_scenes)} sub-scenes."
        )
    if len(lighting_specs) > 1 and bool(
        getattr(scene, "parallel_in_single_scene", False)
    ):
        raise ValueError(
            "Per-environment lighting is not supported when all environments "
            "render in one shared scene."
        )

    loaded: list[LoadedSubSceneLighting] = []
    for env_index, (sub_scene, lighting_spec) in enumerate(
        zip(sub_scenes, lighting_specs, strict=True)
    ):
        render_system = getattr(sub_scene, "render_system", None)
        if render_system is None:
            raise AttributeError(
                f"Sub-scene {env_index} does not expose a render_system for "
                "per-environment ambient lighting."
            )
        render_system.ambient_light = list(lighting_spec.ambient_rgb)
        scene_indices = [env_index]
        point_components = []
        for point_light in lighting_spec.point_lights:
            prev_entities = len(getattr(sub_scene, "entities", ()))
            prev_lights = len(getattr(render_system, "lights", ()))
            returned = scene.add_point_light(
                position=list(point_light.position_xyz),
                color=list(point_light.color_rgb),
                shadow=point_light.shadow or force_point_light_shadows,
                shadow_near=point_light.shadow_near,
                shadow_far=point_light.shadow_far,
                shadow_map_size=point_light.shadow_map_size,
                scene_idxs=scene_indices,
            )
            point_components.append(
                _capture_added_light(
                    sub_scene, render_system, prev_entities, prev_lights, returned
                )
            )
        spot_components = []
        for spot_light in lighting_spec.spot_lights:
            prev_entities = len(getattr(sub_scene, "entities", ()))
            prev_lights = len(getattr(render_system, "lights", ()))
            returned = scene.add_spot_light(
                position=list(spot_light.position_xyz),
                direction=list(spot_light.direction_xyz),
                inner_fov=spot_light.inner_fov_rad,
                outer_fov=spot_light.outer_fov_rad,
                color=list(spot_light.color_rgb),
                shadow=spot_light.shadow,
                shadow_near=spot_light.shadow_near,
                shadow_far=spot_light.shadow_far,
                shadow_map_size=spot_light.shadow_map_size,
                scene_idxs=scene_indices,
            )
            spot_components.append(
                _capture_added_light(
                    sub_scene, render_system, prev_entities, prev_lights, returned
                )
            )
        directional_components = []
        for directional_light in lighting_spec.directional_lights:
            prev_entities = len(getattr(sub_scene, "entities", ()))
            prev_lights = len(getattr(render_system, "lights", ()))
            returned = scene.add_directional_light(
                direction=list(directional_light.direction_xyz),
                color=list(directional_light.color_rgb),
                position=list(directional_light.position_xyz),
                shadow=directional_light.shadow,
                shadow_scale=directional_light.shadow_scale,
                shadow_near=directional_light.shadow_near,
                shadow_far=directional_light.shadow_far,
                shadow_map_size=directional_light.shadow_map_size,
                scene_idxs=scene_indices,
            )
            directional_components.append(
                _capture_added_light(
                    sub_scene, render_system, prev_entities, prev_lights, returned
                )
            )
        loaded.append(
            LoadedSubSceneLighting(
                point_lights=tuple(point_components),
                spot_lights=tuple(spot_components),
                directional_lights=tuple(directional_components),
            )
        )
    return tuple(loaded)


def update_layout_lighting_batch(
    scene: Any,
    loaded_lights: Sequence[LoadedSubSceneLighting],
    lighting_specs: Sequence[LayoutLightingSpec],
) -> None:
    """Update ambient and light colors in-place without rebuilding the scene."""

    sub_scenes = tuple(getattr(scene, "sub_scenes", ()))
    if len(sub_scenes) != len(loaded_lights) or len(sub_scenes) != len(lighting_specs):
        raise ValueError(
            "In-place lighting update requires matching sub-scene, handle, and spec counts; "
            f"got sub_scenes={len(sub_scenes)}, handles={len(loaded_lights)}, "
            f"specs={len(lighting_specs)}."
        )
    for env_index, (sub_scene, handles, lighting_spec) in enumerate(
        zip(sub_scenes, loaded_lights, lighting_specs, strict=True)
    ):
        render_system = getattr(sub_scene, "render_system", None)
        if render_system is None:
            raise AttributeError(
                f"Sub-scene {env_index} does not expose a render_system for "
                "in-place ambient lighting updates."
            )
        render_system.ambient_light = list(lighting_spec.ambient_rgb)
        if (
            len(handles.point_lights) != len(lighting_spec.point_lights)
            or len(handles.spot_lights) != len(lighting_spec.spot_lights)
            or len(handles.directional_lights) != len(lighting_spec.directional_lights)
        ):
            raise ValueError(
                "In-place lighting update cannot change light counts in sub-scene "
                f"{env_index}."
            )
        for component, spec in zip(
            handles.point_lights, lighting_spec.point_lights, strict=True
        ):
            component.color = list(spec.color_rgb)
        for component, spec in zip(
            handles.spot_lights, lighting_spec.spot_lights, strict=True
        ):
            component.color = list(spec.color_rgb)
        for component, spec in zip(
            handles.directional_lights, lighting_spec.directional_lights, strict=True
        ):
            component.color = list(spec.color_rgb)
