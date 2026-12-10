.. meta::
   :description: Install XGBoost with ROCm support for AMD GPUs
   :keywords: amd, rocm, finance, financial, fintech, algorithm, gpu, install, setup, env, docker, pip, package, quick, start, lib

.. _install-xgboost-pip:

*****************************
Install XGBoost with pip
*****************************

Prerequisites
=============

To use XGBoost `3.2.0 <https://github.com/dmlc/xgboost/tree/release_3.2.0>`__ on ROCm, you need the following prerequisites:

- **ROCm version:** `7.2.3 <https://rocm.docs.amd.com/en/docs-7.2.3/>`__, `7.1.1 <https://rocm.docs.amd.com/en/docs-7.1.1/>`__, `7.0.2 <https://rocm.docs.amd.com/en/docs-7.0.2/>`__
- **Operating system:** Ubuntu 24.04
- **GPU platform:** AMD Instinct™ MI355X (ROCm 7.2.3 only), MI325X, MI300X
- **Python:** `3.12 <https://www.python.org/downloads/release/python-31213/>`__, `3.11 <https://www.python.org/downloads/release/python-31115/>`__, `3.10 <https://www.python.org/downloads/release/python-31020/>`__

For a consistent and streamlined setup experience, it's recommended to use
a ROCm development environment Docker container. See
`Install AMD Finance <https://rocm.docs.amd.com/projects/finance/en/docs-26.05/install/install.html>`__ for instructions.

Install using pip
=================

Install the ROCm-enabled XGBoost library using the hash-locked requirements
file published with the `XGBoost 3.2.0 GitHub release
<https://github.com/AMD-Ecosystem/xgboost/releases/tag/3.2.0>`__. The file pins
the XGBoost wheel from the AMD-hosted PyPI (Python Package Index) repository and every
public dependency to an exact version and SHA-256 hash, so pip installs the same tested
set of packages on every system.

Choose the requirements file that matches the ROCm version on your system.

.. tab-set::

   .. tab-item:: ROCm 7.2.3
      :sync: rocm723

      .. code-block:: shell

         pip install --require-hashes --index-url https://pypi.org/simple \
            -r https://github.com/AMD-Ecosystem/xgboost/releases/download/3.2.0/requirements-xgboost-rocm-7.2.3.txt

   .. tab-item:: ROCm 7.1.1
      :sync: rocm711

      .. code-block:: shell

         pip install --require-hashes --index-url https://pypi.org/simple \
            -r https://github.com/AMD-Ecosystem/xgboost/releases/download/3.2.0/requirements-xgboost-rocm-7.1.1.txt

   .. tab-item:: ROCm 7.0.2
      :sync: rocm702

      .. code-block:: shell

         pip install --require-hashes --index-url https://pypi.org/simple \
            -r https://github.com/AMD-Ecosystem/xgboost/releases/download/3.2.0/requirements-xgboost-rocm-7.0.2.txt

Verify your installation
------------------------

Use ``pip show`` to verify your installation:

.. code-block:: shell

   pip show -v xgboost

.. dropdown:: Example output

   .. code-block:: shell-session

      Name: xgboost
      Version: 3.2.0
      Summary: XGBoost Python Package
      ... [output truncated]

After installing XGBoost, import and use the library. For example:

.. code-block:: python

   import xgboost as xgb
   print(f"XGBoost version: {xgb.__version__}")

   # Create sample data
   from sklearn.datasets import make_classification
   X, y = make_classification(n_samples=1000, n_features=10, random_state=42)

   # Test GPU training
   dtrain = xgb.DMatrix(X, label=y)
   params = {'tree_method': 'hist', 'device': 'cuda', 'max_depth': 3}
   model = xgb.train(params, dtrain, num_boost_round=10)
   print("GPU training successful!")
