/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2732
 * Dataset record id: teacher::codenet_64e6b8fbb09be8b8_simple_seed::grounded_direct_v1
 * sample_id: codenet_64e6b8fbb09be8b8_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_fp
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
double dist2(const double *restrict a, const double *restrict b, int n) {
	double sqrt(double);

	double sum = 0.0;
	for (int i = 0; i < n; ++i) {
		double d = a[i] - b[i];
		sum += d * d;
	}
	return sqrt(sum);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double dist2(const double *restrict a, const double *restrict b, int n)
{
	double sqrt(double);

	if (n <= 0) {
		return sqrt(0.0);
	}

	size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
	vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

	for (int i = 0; i < n; ) {
		size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
		vfloat64m1_t va = __riscv_vle64_v_f64m1(a + i, vl);
		vfloat64m1_t vb = __riscv_vle64_v_f64m1(b + i, vl);
		vfloat64m1_t vd = __riscv_vfsub_vv_f64m1(va, vb, vl);
		vfloat64m1_t vdd = __riscv_vfmul_vv_f64m1(vd, vd, vl);
		vsum = __riscv_vfadd_vv_f64m1(vsum, vdd, vl);
		i += (int)vl;
	}

	vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
	vfloat64m1_t vres = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);
	double sum;
	__riscv_vse64_v_f64m1(&sum, vres, 1);
	return sqrt(sum);
}
