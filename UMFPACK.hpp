#pragma once

#include <umfpack.h>

// To use this you need to install SuiteSparse and link against libamd and libumfpack.

namespace Tensors
{
    // TODO: Test whether the code works in the complex case.
    
    template<typename Scal_, IntQ Int_>
    class UMFPACK final
    {
    public:
        
        using Scal = Scal_;
        using Int  = Int_;
  
        using F_T = Scalar::Flag;
        
        using Class_T   = UMFPACK;
        using Pattern_T = Sparse::BinaryMatrixCSR<Int,Int,Sequential>;

        static_assert(SameQ<Scal,Real64> || SameQ<Scal,Complex64>,"");
        
        using Real = Scalar::Real<Scal>;
        
        static_assert( SameQ<Int,Int64> || SameQ<Int,Int32>, "");
        
        class Symbolic;
        class Numeric;
        
        class Control_T
        {
        private:
            
            double c [UMFPACK_CONTROL];
            
        public:
            
            Control_T()
            {
                if constexpr( SameQ<Int,Int64> )
                {
                    if constexpr( SameQ<Scal,Real64> )
                    {
                        umfpack_dl_defaults(&c[0]);
                    }
                    else if constexpr( SameQ<Scal,Complex64> )
                    {
                        umfpack_zl_defaults(&c[0]);
                    }
                }
                else
                {
                    if constexpr( SameQ<Scal,Real64> )
                    {
                        umfpack_di_defaults(&c[0]);
                    }
                    else if constexpr( SameQ<Scal,Complex64> )
                    {
                        umfpack_zi_defaults(&c[0]);
                    }
                }
            }
            
            ~Control_T() = default;

            template<IntQ I>
            const double & operator[]( const I i ) const
            {
                return c[std::clamp(i, I{0}, I{UMFPACK_CONTROL - 1})];
            }
            
            template<IntQ I>
            double & operator[]( const I i )
            {
                return c[std::clamp(i, I{0}, I{UMFPACK_CONTROL - 1})];
            }
            
            static constexpr Size_T size()
            {
                return static_cast<Size_T>(UMFPACK_CONTROL);
            }
        };
        
        
        
        using Info_T    = std::array<double,UMFPACK_INFO>;
        
        static constexpr Real * null = nullptr;
        static constexpr int okayQ = UMFPACK_OK;
        static constexpr bool debugQ = false;
        
#include "src/UMFPACK/Symbolic.hpp"
#include "src/UMFPACK/Numeric.hpp"
        
        
    private:
        
        Symbolic symbolic;
        Numeric  numeric;
        
        Pattern_T pattern;
        Tensor1<Scal,Int> values;
        
        Tensor1<Scal,Int> x_buffer;
        Tensor1<Scal,Int> b_buffer;
        
        Control_T control = {};
//        Info_T    info    = {};
        
        int solve_status    = -1;
        
    public:

        // No default constructor
        UMFPACK() = delete;
        // Destructor
        ~UMFPACK()
        {
            TOOLS_PTIMER(timer,MethodName("~UMFPACK") );
        }
        // Copy constructor
        UMFPACK( const UMFPACK & other ) = delete;
        // Copy assignment operator
        UMFPACK & operator=( const UMFPACK & other ) = delete;
//        // Move constructor
//        UMFPACK( UMFPACK && other ) = delete;
//        // Move assignment operator
//        UMFPACK & operator=( UMFPACK && other ) = default;
        
        template<IntQ ExtInt, IntQ ExtLInt>
        explicit UMFPACK(
            const ExtInt m_, const ExtInt n_, cptr<ExtInt> outer_, cptr<ExtLInt> inner_,
            cref<Control_T> control_ = Control_T()
        )
        :   pattern  { outer_, inner_, int_cast<Int>(m_), int_cast<Int>(n_), Int(1) }
        ,   values   { NonzeroCount()     }
        ,   x_buffer { pattern.ColCount() }
        ,   b_buffer { pattern.RowCount() }
        ,   control  { control_          }
        {
            TOOLS_PTIMER(timer,MethodName("UMFPACK") );
            SymbolicFactorization();
        }
        
        
        template<IntQ ExtInt, IntQ ExtLInt, typename ExtScal>
        explicit UMFPACK(
            const ExtInt m_, const ExtInt n_,
            cptr<ExtInt> outer_, cptr<ExtLInt> inner_, cptr<ExtScal> values_,
            cref<Control_T> control_ = Control_T()
        )
        :   UMFPACK ( m_, n_, outer_, inner_, control_ )
        {
            NumericFactorization(values_);
        }
        
        
        template<typename ExtScal, IntQ ExtInt, IntQ ExtLInt, Parallel_T ExtparQ>
        explicit UMFPACK(
            cref<Sparse::MatrixCSR<ExtScal,ExtInt,ExtLInt,ExtparQ>> A,
            cref<Control_T> control_ = Control_T()
        )
        :   UMFPACK( A.RowCount(), A.ColCount(), A.Outer().data(), A.Inner().data(), A.Values().data(), control_ )
        {}
        
        template<typename ExtScal, IntQ ExtInt, IntQ ExtLInt, Parallel_T ExtparQ>
        explicit UMFPACK(
            cref<Sparse::BinaryMatrixCSR<ExtScal,ExtInt,ExtparQ>> A,
            cref<Control_T> control_ = Control_T()
        )
        :   UMFPACK( A.RowCount(), A.ColCount(), A.Outer().data(), A.Inner().data(), control_ )
        {}

        
    public:
        
        Int RowCount() const
        {
            return pattern.RowCount();
        }
        
        Int ColCount() const
        {
            return pattern.ColCount();
        }
        
        Int NonzeroCount() const
        {
            return pattern.NonzeroCount();
        }
        
        cref<Pattern_T> GetPattern() const
        {
            return pattern;
        }
        
        cref<Tensor1<Scal,Int>> Values() const
        {
            return values;
        }
        
        mref<Tensor1<Scal,Int>> Values()
        {
            return values;
        }
        
        cref<Control_T> Controls() const
        {
            return control;
        }
        
//        cref<Info_T> Info() const
//        {
//            return info;
//        }
        
        int SymbolicStatus() const
        {
            return symbolic.Status();
        }
        
        bool SymbolicReadyQ() const
        {
            return symbolic.ReadyQ();
        }
        
        int NumericStatus() const
        {
            return numeric.Status();
        }
        
        bool NumericReadyQ() const
        {
            return numeric.ReadyQ();
        }
        
        int SolveStatus() const
        {
            return solve_status;
        }
        
        void SymbolicFactorization()
        {
            TOOLS_PTIMER(timer,MethodName("SymbolicFactorization") );
            
            if( symbolic.ReadyQ() && (symbolic.Status() == okayQ) )
            {
                Msgr::wprint("SymbolicFactorization", "The symbolics factorization is already performed and in valid state. Aborting.");
                return;
            }
            
            symbolic = Symbolic(
                pattern.RowCount(),
                pattern.ColCount(),
                pattern.Outer().data(),
                pattern.Inner().data(),
                control
            );
        }

        
        // You can either fill this->Values().data() and call this->NumericFactorization() or you can provide a pointer to the array of nonzero values.
        template<typename ExtScal>
        void NumericFactorization( cptr<ExtScal> a_ )
        {
            values.Read(a_);
            NumericFactorization();
        }
        
        void NumericFactorization()
        {
            TOOLS_PTIMER(timer,MethodName("NumericFactorization"));

            // Make sure to deallocate first to not increase peak memory.
            numeric = Numeric();
            
            numeric = Numeric(
                symbolic,
                pattern.Outer().data(),
                pattern.Inner().data(),
                values.data(),
                control
            );
        }
        
    private:
        
        template<Op op>
        constexpr int SolveMode()
        {
            static_assert(
                (op == Op::Id       ) || (op == Op::Trans) ||
                (op == Op::ConjTrans) || (op == Op::Conj ), ""
            );
            
            // UMFPACK works with CSC format; we use CSR format.
            // Hence, we have to make sure that things are correctly transposed.
            
            switch( op )
            {
                case Op::Trans:     return UMFPACK_A;
                
                case Op::Id:        return UMFPACK_Aat;
                
                case Op::Conj:      return UMFPACK_At;
                    
                // Here it becomes hacky.
                // We also have to conjugate the inputs and outputs.
                case Op::ConjTrans: return UMFPACK_A;
            }
        }
        
    public:
        
        template<
            Op op = Op::Id, F_T alpha_flag, F_T beta_flag,
            typename a_T, typename B_T, typename b_T, typename X_T
        >
        int Solve( const a_T alpha, cptr<B_T> B, const b_T beta, mptr<X_T> X )
        {
            constexpr auto tag = ct_string("Solve")
                + "<" + TypeName<a_T>
                + "," + TypeName<B_T>
                + "," + TypeName<b_T>
                + "," + TypeName<X_T>
                + ">";

            TOOLS_PTIMER(timer,MethodName(tag));
            
            constexpr auto msg = ". Aborting.";
            
            if( !numeric.ReadyQ() )
            {
                Msgr::eprint(tag, "NumericFactorization has not been called, yet", msg );
                return 1;
            }
            
            if( numeric.Status() != okayQ )
            {
                Msgr::eprint(tag, "Called without valid numeric factorization. numeric.Status() = ", numeric.Status(), msg );
                return 1;
            }
            
            // UMFPACK works with CSC format; we prefer CSR format.
            // Hence, we have to make sure that things are correctly transposed.

            const int mode = this->template SolveMode<op>();

            // We have to conjugate x to emulate the conjugate-transpose solve.
            combine_buffers<
                F_T::Plus, F_T::Zero, VarSize, Sequential,
                (op == Op::ConjTrans) ? Op::Conj : Op::Id, Op::Id
            >(
                Scal(1), B, Scal(0), b_buffer.data(), pattern.RowCount()
            );

            Real * x_ptr = reinterpret_cast<Real *>(x_buffer.data());
            Real * b_ptr = reinterpret_cast<Real *>(b_buffer.data());
            
            Int  * Ap = pattern.Outer().data();
            Int  * Ai = pattern.Inner().data();
            Real * Ax = reinterpret_cast<Real *>(values.data());
            
            if constexpr( SameQ<Int,Int64> )
            {
                if constexpr( SameQ<Scal,Real64> )
                {
                    solve_status = umfpack_dl_solve(
                        mode, Ap, Ai, Ax, x_ptr, b_ptr, numeric.ptr, &control[0], null
                    );
                }
                else if constexpr( SameQ<Scal,Complex64> )
                {
                    solve_status = umfpack_zl_solve(
                        mode, Ap, Ai, Ax, null, x_ptr, null, b_ptr, numeric.ptr, &control[0], null
                    );
                }
            }
            else
            {
                if constexpr( SameQ<Scal,Real64> )
                {
                    solve_status = umfpack_di_solve(
                        mode, Ap, Ai, Ax, x_ptr, b_ptr, numeric.ptr, &control[0], null
                    );
                }
                else if constexpr( SameQ<Scal,Complex64> )
                {
                    solve_status = umfpack_zi_solve(
                        mode, Ap, Ai, Ax, null, x_ptr, null, b_ptr, null, numeric.ptr, &control[0], null
                    );
                }
            }
            
            if( solve_status != 0 )
            {
                Msgr::eprint("Solve", "Returned error code is ", solve_status, ".");
                return solve_status;
            }

            // We have to conjugate x to emulate the conjugate-transpose solve.
            combine_buffers<
                alpha_flag, beta_flag, VarSize, Sequential,
                (op == Op::ConjTrans) ? Op::Conj : Op::Id, Op::Id
            >(
                alpha, x_buffer.data(), beta, X, ColCount()
            );
            
            return 0;
        }
        
        template<Op op = Op::Id, typename B_T, typename X_T>
        void Solve( cptr<B_T> B, mptr<X_T> X )
        {
            this->template Solve<op,F_T::Plus,F_T::Zero>( Scal(1), B, Scal(0), X );
        }
        
        std::pair<Scal,Real> Determinant()
        {
            constexpr auto tag = ct_string("Determinant");
            
            TOOLS_PTIMER(timer,MethodName(tag));
            
            if( !symbolic.ReadyQ() )
            {
                Msgr::eprint(tag, "SymbolicFactorization has not been called, yet." );
                
                return std::pair<Scal,Real>( Scalar::NaN<Scal>, 0 );
            }
            
            // TODO: If the factorization reports that the matrix is singular, then we should return 0, not NaN.
            if( (symbolic.Status() != okayQ)  )
            {
                Msgr::wprint(tag, "Called without valid symbolic factorization. symbolic.Status() = ", symbolic.Status(), "." );
                return std::pair<Scal,Real>( Scalar::NaN<Scal>, 0 );
            }
            
            if( !numeric.ReadyQ() )
            {
                Msgr::eprint(tag, "NumericFactorization has not been called, yet." );
                return std::pair<Scal,Real>( Scalar::NaN<Scal>, 0 );
            }
            
            if( numeric.Status() == UMFPACK_WARNING_singular_matrix )
            {
                return std::pair<Scal,Real>( Scal{0}, 0 );
            }
            
            if( numeric.Status() != okayQ )
            {
                Msgr::wprint(tag, "Called without valid numeric factorization. numeric.Status() = ", numeric.Status(), "." );
                return std::pair<Scal,Real>( Scalar::NaN<Scal>, 0 );
            }
            
            Scal Mx;
            Real Ex;
            
            int status = 0;
            
            // TODO: We might want to check info[UMFPACK_WARNING_determinant_underflow] and info[UMFPACK_WARNING_determinant_overflow.
            
            if constexpr( SameQ<Int,Int64> )
            {
                if constexpr( SameQ<Scal,Real64> )
                {
                    status = umfpack_dl_get_determinant(
                        &Mx, &Ex, numeric.ptr, null
                    );
                }
                else if constexpr( SameQ<Scal,Complex64> )
                {
                    status = umfpack_zl_get_determinant(
                        reinterpret_cast<Real *>(&Mx), null, &Ex, numeric.ptr, null
                    );
                }
            }
            else if constexpr( SameQ<Int,Int32> )
            {
                if constexpr( SameQ<Scal,Real64> )
                {
                    status = umfpack_di_get_determinant(
                        &Mx, &Ex, numeric.ptr, null
                    );
                }
                else if constexpr( SameQ<Scal,Complex64> )
                {
                    status = umfpack_zi_get_determinant(
                        reinterpret_cast<Real *>(&Mx), null, &Ex, numeric.ptr, null
                    );
                }
            }
            
            if( status != 0 )
            {
                Msgr::eprint(tag, "Returned error code is ", status, ".");
            }
            
            return std::pair<Scal,Real>( Mx, Ex );
        }
    public:
        
        using Msgr = Tools::Messenger<Class_T>;
                
        template<typename A>
        static consteval auto MethodName( const A & tag )
        {
            return Msgr::MethodName(tag);
        }
        
        static consteval auto ClassName()
        {
            return ct_string("UMFPACK<") + TypeName<Scal> + "," + TypeName<Int> + ">";
        }
        
    }; // class UMFPACK
    
} // namespace Tensors
