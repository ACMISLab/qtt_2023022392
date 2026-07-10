/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7134
 * Dataset record id: teacher::codenet_e108f3fe12bb78c5_simple_seed::grounded_direct_v1
 * sample_id: codenet_e108f3fe12bb78c5_simple_seed
 * split: val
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
double f(long long p, long long q, const float *restrict x, float *restrict y, int n){
	double s1=1;
	for(long long i=1;i<=q;i++){
		s1*=(p-i+1);
	}
	for(long long i=1;i<=q;i++){
		s1/=(i);
	}
	float scale=(float)s1;
	for(int i=0;i<n;i++){
		y[i]=x[i]*scale;
	}
	return s1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double f(long long p, long long q, const float *restrict x, float *restrict y, int n)
{
	double s1 = 1.0;
	for (long long i = 1; i <= q; i++) {
		s1 *= (double)(p - i + 1);
	}
	for (long long i = 1; i <= q; i++) {
		s1 /= (double)i;
	}

	float scale = (float)s1;

	if (n > 0) {
		size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
		int i = 0;
		for (; i + (int)vlmax <= n; i += (int)vlmax) {
			size_t vl = vlmax;
			vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);
			vfloat32m1_t vout = __riscv_vfmul_vf_f32m1(vx, scale, vl);
			__riscv_vse32_v_f32m1(y + i, vout, vl);
		}
		if (i < n) {
			size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
			vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);
			vfloat32m1_t vout = __riscv_vfmul_vf_f32m1(vx, scale, vl);
			__riscv_vse32_v_f32m1(y + i, vout, vl);
		}
	}

	return s1;
}
