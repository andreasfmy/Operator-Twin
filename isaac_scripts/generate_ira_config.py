"""Genera el archivo de configuracion de IRA para el escenario de picking colaborativo.

Uso:
    python3 generate_ira_config.py                      # escribe picker_config.yaml
    python3 generate_ira_config.py ruta/salida.yaml     # escribe en otra ruta

Para cambiar el escenario, edita solo la seccion PARAMETROS y vuelve a ejecutar.
"""
import sys
import yaml

# =====================================================================
# PARAMETROS
# =====================================================================
VERSION = "1.7.0"
SEED = 1406217923
STAGE_PATH = "/home/andrea/Desktop/warehouse/Picking.usd"
SIMULATION_DURATION = 600.0                 # s
CHARACTER_ASSETS = "Isaac/People/Characters/"

SPEED = [1.0, 1.2]                          # m/s al caminar
PICK_TIME = [3.0, 6.0]                      # s, recoger un producto
PACK_TIME = [5.0, 10.0]                     # s, empaquetar un pedido
IDLE_TIME = [1.0, 1.0]                      # s, cada repeticion de la espera

# Cada picker y la carpeta de sus waypoints
PICKERS = {
    "Picker_A": "/Waypoints/Aisle_01",
    "Picker_B": "/Waypoints/Aisle_02",
}
# Posicion inicial de cada picker (un Wait_ de su pasillo)
PICKER_HOME = "Wait_Lower_Left_02"

# Ubicaciones de picking: Lower/Upper x Left/Right x 01/02
LOCATIONS = [
    f"{row}_{side}_{n}"
    for row in ("Lower", "Upper")
    for side in ("Left", "Right")
    for n in ("01", "02")
]

RECEIVER_NAME = "Receiver"
RECEIVER_DIR = "/Waypoints/Receiver"


# =====================================================================
# BLOQUES DE COMPORTAMIENTO
# =====================================================================
def patrol(prim_path):
    return {"patrol": {"speed_range": list(SPEED), "target_prims": [prim_path]}}


def stop(time_range):
    return {"stop": {"time_range": list(time_range)}}


def event_trigger(event_name, behaviors):
    return {"event_trigger": {"event": event_name, "priority": 10,
                              "behavior": behaviors}}


def time_trigger(time, behaviors):
    return {"time_trigger": {"time": time, "priority": 10,
                             "behavior": behaviors}}


def base_group():
    return {
        "num": 1,
        "asset_path": CHARACTER_ASSETS,
        "semantic_labels": [["class", "character"]],
        "routines": [stop(IDLE_TIME)],        # sin ordenes: esperar quieto
    }


# =====================================================================
# GRUPOS
# =====================================================================
def picker_group(name, wp_dir):
    group = base_group()
    triggers = [
        # Al empezar: caminar a la posicion inicial de su pasillo
        time_trigger(0.0, [patrol(f"{wp_dir}/{PICKER_HOME}")]),
    ]
    # Una orden por ubicacion: ir, recoger y volver a Wait_ mirando al pasillo
    for loc in LOCATIONS:
        wait = f"{wp_dir}/Wait_{loc}"
        shelf = f"{wp_dir}/Shelf_{loc}"
        triggers.append(event_trigger(f"{name}.{loc}", [
            patrol(wait),
            patrol(shelf),
            stop(PICK_TIME),
            patrol(wait),
        ]))
    group["triggers"] = triggers
    return group


def receiver_group():
    pack = f"{RECEIVER_DIR}/Pack"
    wait = f"{RECEIVER_DIR}/Wait"
    receive = f"{RECEIVER_DIR}/Receive"
    group = base_group()
    group["triggers"] = [
        # Al empezar: ir a su puesto llegando desde Wait (mirando a R_Drop)
        time_trigger(0.0, [patrol(pack), patrol(wait), patrol(receive)]),
        # Orden tras recibir un pedido: empaquetar y volver a su puesto
        event_trigger(f"{RECEIVER_NAME}.Pack", [
            patrol(pack),
            stop(PACK_TIME),
            patrol(wait),
            patrol(receive),
        ]),
    ]
    return group


# =====================================================================
# ARCHIVO COMPLETO
# =====================================================================
def build_config():
    groups = {name: picker_group(name, wp_dir) for name, wp_dir in PICKERS.items()}
    groups[RECEIVER_NAME] = receiver_group()
    return {
        "isaacsim.replicator.agent": {
            "version": VERSION,
            "seed": SEED,
            "environment": {"base_stage_asset_path": STAGE_PATH},
            "simulation_duration": SIMULATION_DURATION,
            "character": {
                "root_prim_path": "/World/Characters",
                "groups": groups,
            },
        }
    }


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else "picker_config.yaml"
    config = build_config()
    with open(out_path, "w") as f:
        yaml.safe_dump(config, f, sort_keys=False, default_flow_style=None,
                       width=120)

    events = [f"{p}.{loc}" for p in PICKERS for loc in LOCATIONS]
    events.append(f"{RECEIVER_NAME}.Pack")
    print(f"Escrito {out_path} con {len(events)} eventos:")
    for e in events:
        print(f"  {e}")


if __name__ == "__main__":
    main()
