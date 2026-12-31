from setuptools import setup
setup(name="go2_b3",version="0.1.0",packages=["go2_b3"],
      data_files=[("share/ament_index/resource_index/packages",["resource/go2_b3"]),
                  ("share/go2_b3",["package.xml"])],
      package_data={"go2_b3":["models/*","models/assets/*"]},
      install_requires=["setuptools","mujoco==3.3.7","numpy>=1.26"],
      zip_safe=False,maintainer="Go2 B3 contributors",maintainer_email="maintainer@example.invalid",
      description="Isolated Go2 torque-controlled MuJoCo simulation",
      license="Apache-2.0 AND BSD-3-Clause AND LicenseRef-MITNC-1.0",
      entry_points={"console_scripts":["sim_node = go2_b3.ros_node:main","ros_smoke = go2_b3.ros_smoke:main"]})
