// Refactor one Tensors::UMFPACK object six times (5-point Laplacian on a 100 x 100 grid).

#define TOOLS_ENABLE_PROFILER

#include <cstdint>
#include <vector>

#ifdef __APPLE__
    #include "../../Accelerate.hpp"
#else
    #include "../../OpenBLAS.hpp"
#endif
#include "../../Tensors.hpp"
#include "../../UMFPACK.hpp"
#include "../../src/Sparse/ApproximateMinimumDegree.hpp"
#include "../../src/Sparse/Metis.hpp"
#include "../../Sparse.hpp"

using namespace Tensors;
using namespace Tensors;

using Scal   = double;
using Real   = Scalar::Real<Scal>;

using LInt   = Int64;
using Int    = Int64;

using UMFPACK_T = Tensors::UMFPACK<Scal,Int>;
using Cholesky_T = Tensors::Sparse::CholeskyDecomposition<Scal,Int,LInt,Parallel>;

int main()
{
    Profiler::Clear();
    
    Int reps = 1;
    
    Int grid_size = 1024;
    Scal mass = 1;
    Scal reg  = 0;
    Int thread_count = 8;

    TOOLS_DUMP(grid_size);
    TOOLS_DUMP(TypeName<Scal>);
    TOOLS_DUMP(TypeName<Int>);
    TOOLS_DUMP(TypeName<LInt>);
    
//    {
//        tic("Assemble matrix");
//        Sparse::MatrixCSR<Scal,Int,LInt,Parallel> A = Sparse::GridLaplacian<Scal,Int,LInt>(grid_size,mass,thread_count);
//        toc("Assemble matrix");
//        
//        tic("Write matrix");
//        A.WriteToFile("/Users/Henrik/a.txt");
//        toc("Write matrix");
//    }
    
//    tic("Read matrix");
//    auto A = Sparse::MatrixCSR<Scal,Int,LInt,Parallel>::FromFile("/Users/Henrik/a.txt", thread_count);
//    toc("Read matrix");
    
    tic("Assemble matrix");
    Sparse::MatrixCSR<Scal,Int,LInt,Parallel> A = Sparse::GridLaplacian<Scal,Int,LInt>(grid_size,mass,thread_count);
    toc("Assemble matrix");
    
//    Tensor2<Scal,LInt> A_dense ( A.RowCount(), A.ColCount() );
//    A.WriteDense(A_dense.data(),A.ColCount());
//    TOOLS_DUMP(A_dense);
    
    
    tic("UMFPACK SymbolicFactorization");
//    UMFPACK_T umf(A);
    UMFPACK_T umf(A.RowCount(), A.ColCount(), A.Outer().data(), A.Inner().data());
    toc("UMFPACK SymbolicFactorization");
    
    tic("UMFPACK NumericFactorization");
    umf.NumericFactorization();
    toc("UMFPACK NumericFactorization");
    
    print("");
    logprint("");
    
    print("");
    tic("AMD");
        auto perm = Sparse::ApproximateMinimumDegree<Int,Parallel>()(
            A.Outer().data(), A.Inner().data(), A.RowCount(), A.ThreadCount()
        );
    toc("AMD");
    
    tic("Cholesky constructor");
        Cholesky_T::Settings_T args {
            .thread_count         = thread_count,
            .permutation_method   = Cholesky_T::PermutationMethod_T::AMD,
            .supernode_strategy   = Cholesky_T::SupernodeStrategy_T::Fundamental,
//            .supernode_strategy   = Cholesky_T::SupernodeStrategy_T::Maximal,
//            .supernode_strategy   = Cholesky_T::SupernodeStrategy_T::Amalgamated,
            .factorization_method = Cholesky_T::FactorizationMethod_T::Multifrontal,
//            .factorization_method = Cholesky_T::FactorizationMethod_T::LeftLooking,
            .delay_symbolicQ      = true,
            .delay_valuesQ        = true,
            .delay_numericQ       = true
        };
    
//        Cholesky_T S (A.Outer().data(), A.Inner().data(), std::move(perm), args);
    
    Cholesky_T S (A.Outer().data(), A.Inner().data(), (Scal*)nullptr, (Int*)nullptr,  A.RowCount(), args);
    
//        Cholesky_T S (A, std::move(perm), args);
    toc("Cholesky constructor");

    print("");
    
    tic("Cholesky symbolic");
    {
        TOOLS_DUMP(S.SupernodeStrategy());
        S.SymbolicFactorization();
    }
    toc("Cholesky symbolic");
    
    tic("Cholesky numeric factorization");
    {
        TOOLS_DUMP(S.FactorizationMethod());
        S.NumericFactorization(A.Values().data(), reg);
    }
    toc("Cholesky numeric factorization");

    
    Cholesky_T::Settings_T args_AMD {
        .thread_count         = thread_count,
        .permutation_method   = Cholesky_T::PermutationMethod_T::AMD,
        .supernode_strategy   = Cholesky_T::SupernodeStrategy_T::Fundamental,
        .factorization_method = Cholesky_T::FactorizationMethod_T::Multifrontal,
        .delay_symbolicQ      = false,
        .delay_valuesQ        = false,
        .delay_numericQ       = false
    };
    
    Cholesky_T::Settings_T args_Metis {
        .thread_count         = thread_count,
        .permutation_method   = Cholesky_T::PermutationMethod_T::Metis,
        .supernode_strategy   = Cholesky_T::SupernodeStrategy_T::Fundamental,
        .factorization_method = Cholesky_T::FactorizationMethod_T::Multifrontal,
        .delay_symbolicQ      = false,
        .delay_valuesQ        = false,
        .delay_numericQ       = false
    };
    
    
    print("\nTesting Metis\n");
    logprint("\nTesting Metis\n");
    
    tic("Cholesky constructor from pointers -- Metis");
    {
        Cholesky_T S2 (A.Outer().data(), A.Inner().data(), A.Values().data(), (Int*)nullptr, A.RowCount(), args_Metis);
        TOOLS_DUMP(S2.ThreadCount());
        TOOLS_DUMP(S2.PermutationMethod());
        TOOLS_DUMP(S2.SupernodeStrategy());
        TOOLS_DUMP(S2.FactorizationMethod());
    }
    toc("Cholesky constructor from pointers -- Metis");
    
    print("");
    logprint("");
    
    tic("Cholesky constructor from matrix -- Metis");
    {
        Cholesky_T S3 (A, args_Metis);
        TOOLS_DUMP(S3.ThreadCount());
        TOOLS_DUMP(S3.PermutationMethod());
        TOOLS_DUMP(S3.SupernodeStrategy());
        TOOLS_DUMP(S3.FactorizationMethod());
    }
    toc("Cholesky constructor from matrix -- Metis");
    
    print("");
    logprint("");
    
    print("\nTesting AMD\n");
    logprint("\nTesting AMD\n");
    
    print("");
    logprint("");
    
    tic("Cholesky constructor from pointers -- AMD");
    for( Int rep = 0 ; rep < reps; ++rep )
    {
        Cholesky_T S2 (A.Outer().data(), A.Inner().data(), A.Values().data(), (Int*)nullptr, A.RowCount(), args_AMD);
        TOOLS_DUMP(S2.ThreadCount());
        TOOLS_DUMP(S2.PermutationMethod());
        TOOLS_DUMP(S2.SupernodeStrategy());
        TOOLS_DUMP(S2.FactorizationMethod());
    }
    toc("Cholesky constructor from pointers -- AMD");
    
    print("");
    logprint("");
    
    tic("Cholesky constructor from matrix --AMD");
    {
        Cholesky_T S3 (A, args_AMD);
        TOOLS_DUMP(S3.ThreadCount());
        TOOLS_DUMP(S3.PermutationMethod());
        TOOLS_DUMP(S3.SupernodeStrategy());
        TOOLS_DUMP(S3.FactorizationMethod());
    }
    toc("Cholesky constructor from matrix -- AMD");
    
    
    //    Solver_T solver( std::move(A), std::move(perm) );
    
    
    //    TOOLS_LOGDUMP(solver.SymbolicStatus());
    //    TOOLS_LOGDUMP(solver.SymbolicReadyQ());
    //    TOOLS_LOGDUMP(solver.NumericStatus());
    //    TOOLS_LOGDUMP(solver.NumericReadyQ());
    
//    Tensor1<Scal,Int> values ( pattern.NonzeroCount() );
    
//    for( int f = 1; f <= 6; ++f)
//    {
//        TOOLS_DUMP(f);
//
//        tic("NumericFactorization");
//        solver.NumericFactorization(A.Values().data());
//        toc("NumericFactorization");
//    }
    
    return 0;
}
