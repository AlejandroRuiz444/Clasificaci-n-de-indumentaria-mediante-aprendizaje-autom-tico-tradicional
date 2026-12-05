import numpy as np

from src import zones_pose as ZP

PROPS = {"head": [0.3, 0.0, 0.7, 0.15], "torso": [0.1, 0.15, 0.9, 0.55], "feet": [0.0, 0.87, 1.0, 0.99]}


def persona(sc_val=0.9):
    kp = np.zeros((17, 2)); sc = np.full(17, sc_val)
    kp[0] = (100, 40); kp[1] = (95, 35); kp[2] = (105, 35); kp[3] = (88, 40); kp[4] = (112, 40)
    kp[5], kp[6], kp[11], kp[12] = (80, 70), (120, 70), (85, 140), (115, 140)
    kp[13], kp[14], kp[15], kp[16] = (85, 190), (115, 190), (85, 240), (115, 240)
    return kp, sc


def test_rel_apply_ida_y_vuelta():
    anc = (10.0, 20.0, 30.0, 40.0)
    gt = (12.0, 25.0, 33.0, 55.0)
    assert np.allclose(ZP.apply(ZP.rel(gt, anc), anc), gt)


def test_dos_pies_y_zonas_por_pose():
    kp, sc = persona()
    par = {"head": [0, -1, 1, 1], "torso": [0, 0, 1, 1], "feet": [0, 0, 1, 1]}
    r = ZP.zone_rois((70, 20, 130, 250), kp, sc, par, PROPS)
    assert [z for z, _, _ in r].count("feet") == 2 and all(o == "pose" for _, _, o in r)


def test_cae_a_proporciones_fijas_si_no_hay_puntos_visibles():
    kp, sc = persona(0.0)
    par = {"head": [0, -1, 1, 1], "torso": [0, 0, 1, 1], "feet": [0, 0, 1, 1]}
    r = ZP.zone_rois((70, 20, 130, 250), kp, sc, par, PROPS)
    assert len(r) == 3 and all(o == "fijo" for _, _, o in r)
