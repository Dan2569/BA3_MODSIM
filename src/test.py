from email.policy import default

import scenario as sc
import sys

def main(*args, **kwrgs):
    # True pour 1 voie, False pour 4 voies
    arg_sc   = sys.argv[1]
    arg_lane = sys.argv[2]

    match arg_sc:
        case "s1":
            scenario = sc.ScenarioType.S1
        case "s2":
            scenario = sc.ScenarioType.S2
        case "s3":
            scenario = sc.ScenarioType.S3
        case _:    raise ValueError(f"Unknown scenario: {arg}")

    match arg_lane:
        case "1":
            single_lane = False
        case _:
            single_lane = True

    sc.Scenario(scenario, single_lane)

if __name__ == "__main__":
    main()
    # True pour 1 voie, False pour 4 voies
