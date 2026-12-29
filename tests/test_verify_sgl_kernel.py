from __future__ import annotations

import unittest

from service.verify_sgl_kernel import _has_target_arch, _missing_libraries


class SGLKernelVerificationTests(unittest.TestCase):
    def test_missing_libraries_extracts_only_unresolved_entries(self):
        output = """
            libtorch.so => /opt/venv/lib/python3.12/site-packages/torch/lib/libtorch.so
            libcuda.so.1 => not found
            libnuma.so.1 => not found
        """
        self.assertEqual(
            _missing_libraries(output),
            {"libcuda.so.1", "libnuma.so.1"},
        )

    def test_target_arch_detects_sm89_cubin(self):
        output = "ELF file 3: common_ops.abi3.3.sm_89.cubin"
        self.assertTrue(_has_target_arch(output))

    def test_target_arch_rejects_unrelated_cubins(self):
        output = "ELF file 1: common_ops.abi3.1.sm_90.cubin"
        self.assertFalse(_has_target_arch(output))


if __name__ == "__main__":
    unittest.main()
