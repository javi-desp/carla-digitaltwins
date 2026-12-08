"""Bind pedestrian rigs to exclusive stages and size their crossing clearance."""
import math


def connect_logic(logic, signals, controller_of, junction_of, strict=None):
    """``strict`` (default: env TWIN_STRICT_RIGS=1) raises on a stage it cannot bind; otherwise
    that stage's pedestrian heads keep the vehicle controller's cycle and are reported, so one
    odd junction no longer cancels every traffic light of the map (AlicanteGrande, ped_j547)."""
    import os
    if strict is None:
        strict = os.environ.get('TWIN_STRICT_RIGS') == '1'
    pedestrians = [s for s in signals if s.get('kind') == 'ped']
    by_controller = {}
    skipped = {}
    for signal in pedestrians:
        sid = str(signal['id'])
        cid = controller_of[sid]
        all_ped = {str(s['id']) for s in pedestrians}
        if not cid.startswith('ped_') or any(
                other not in all_ped and controller == cid
                for other, controller in controller_of.items()):
            if strict:
                raise ValueError('Pedestrian stage is not exclusive: ' + cid)
            skipped[cid] = 'not exclusive'
            continue
        by_controller.setdefault(cid, []).append(signal)
    clearance = {}
    for cid, members in list(by_controller.items()):
        crossings = {}
        for signal in members:
            crossings.setdefault((signal['road_id'], round(signal['s'], 4)), []).append(signal)
        longest = 0.0
        bad = [pair for pair in crossings.values() if len(pair) != 2]
        if bad:
            if strict:
                raise ValueError('Expected two pedestrian heads per crossing: ' + str(bad[0]))
            skipped[cid] = 'crossing without two heads'
            del by_controller[cid]
            continue
        for a, b in crossings.values():
            longest = max(longest, math.hypot(a['x']-b['x'], a['y']-b['y']))
        # After WALK ends, allow the last entrant to finish at 1.2 m/s, plus 2 s.
        clearance[cid] = math.ceil(longest / 1.2) + 2.0
    ped_ids = {str(s['id']) for cid, members in by_controller.items() for s in members}
    if skipped:
        print('[pedestrian_logic] %d pedestrian stage(s) left on the vehicle cycle: %s'
              % (len(skipped), ', '.join('%s (%s)' % kv for kv in sorted(skipped.items()))), flush=True)
    seen = set()
    for entry in logic['TrafficLights']:
        sid = str(entry['SignalID'])
        if sid not in ped_ids:
            continue
        cid = controller_of[sid]
        entry['TrafficLightGroupID'] = cid
        entry['JunctionID'] = int(junction_of[cid])
        entry['Timing'].update(GreenDuration=10.0, AmberDuration=0.0,
                               RedDuration=clearance[cid])
        seen.add(sid)
    if seen != ped_ids:
        raise ValueError('Missing pedestrian rigs in map logic: ' + str(ped_ids-seen))
    return clearance
