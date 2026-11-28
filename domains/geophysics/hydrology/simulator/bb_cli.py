import json
import os
import urllib.request
import fire

SERVER_URL = os.environ.get("BB_SERVER_URL", "http://127.0.0.1:9200")


def call(method, **params):
    payload = json.dumps({"method": method, "params": params}).encode()
    request = urllib.request.Request(SERVER_URL, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=172800) as response:
        result = json.loads(response.read())
    if not result.get("success"):
        raise RuntimeError(result.get("error", "simulator request failed"))
    return result["result"]


class CLI:
    def list_catchments(self, output_name="catchments"):
        return call("list_catchments", output_name=output_name)

    def get_forcing(self, catchment, start=None, end=None, output_name="forcing"):
        return call("get_forcing", catchment=catchment, start=start, end=end, output_name=output_name)

    def run(self, parameters, catchment, start=None, end=None, initial_states=None, save_states=False, output_name="run1"):
        return call("run", parameters=parameters, catchment=catchment, start=start, end=end,
                    initial_states=initial_states, save_states=save_states, output_name=output_name)


if __name__ == "__main__":
    fire.Fire(CLI)
