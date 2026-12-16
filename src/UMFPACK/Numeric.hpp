class Numeric
{
public:
    
    friend class UMFPACK;
    
private:
    
    void * ptr  = nullptr;
    int status  = - 1000;
    bool readyQ = false;
    
    static constexpr Real * null = nullptr;
public:
    
    Numeric() = default;
    
    Numeric(
        cref<Symbolic> symbolic,
        cptr<Int> Ap,
        cptr<Int> Ai,
        const Scal * const values,
        cref<Control_T> control
    )
    {
        TOOLS_PTIMER(timer,MethodName("Numeric") );
        
        if constexpr ( debugQ )
        {
            TOOLS_LOGDUMP(ptr);
        }
        
        if( !symbolic.ReadyQ() )
        {
            Msgr::eprint("Numeric", "Called with uninitialized symbolic factorization. Returning invalid numeric factorization.");
        }
        
        if( symbolic.Status() != okayQ )
        {
            Msgr::eprint("Numeric", "Called with invalid symbolic factorization. symbolic_status = ", symbolic.Status(), ". Message: ", symbolic.StatusMessage(), " Returning invalid numeric factorization."
            );
        }
        
        const Real * const Ax = reinterpret_cast<const Real * const>(values);

        if constexpr( SameQ<Int,Int64> )
        {
            if constexpr( SameQ<Scal,Real64> )
            {
                status = umfpack_dl_numeric(Ap, Ai, Ax, symbolic.ptr, &ptr,&control[0], null);
            }
            else if constexpr( SameQ<Scal,Complex64> )
            {
                status = umfpack_zl_numeric(Ap, Ai, Ax, null, symbolic.ptr, &ptr, &control[0], null);
            }
        }
        else //  if constexpr( SameQ<Int,Int32> )
        {
            if constexpr( SameQ<Scal,Real64> )
            {
                status = umfpack_di_numeric(Ap, Ai, Ax, symbolic.ptr, &ptr, &control[0], null);
            }
            else if constexpr( SameQ<Scal,Complex64> )
            {
                status = umfpack_zi_numeric(Ap, Ai, Ax, null, symbolic.ptr, &ptr, &control[0], null);
            }
        }
        
        if constexpr ( debugQ )
        {
            TOOLS_LOGDUMP(status);
            TOOLS_LOGDUMP(StatusMessage());
            TOOLS_LOGDUMP(ptr);
        }

        if( status != okayQ )
        {
            Msgr::eprint("Numeric", "Returned error code is ", status, ". Message: ", Numeric::StatusMessage(), "." );
            readyQ = false;
            return;
        }
        
        readyQ = true;
        
        if constexpr ( debugQ )
        {
            TOOLS_LOGDUMP(ptr);
        }
    }
    
    Numeric (const Numeric &) = delete;
    Numeric & operator= (const Numeric &) = delete;
    
    friend void swap ( Numeric & A, Numeric & B )  noexcept
    {
        if( &A == &B ) { return; }
        std::swap(A.ptr   , B.ptr   );
        std::swap(A.status, B.status);
        std::swap(A.readyQ, B.readyQ);
    }
    
    Numeric( Numeric && other )  noexcept
    {
        swap(*this,other);
    }
    
    Numeric & operator=( Numeric && other ) noexcept
    {
        swap(*this,other);
        
        return *this;
    }
    
    ~Numeric()
    {
        TOOLS_PTIMER(timer,MethodName("~Numeric") );
        
        if( ptr == nullptr ) { return; }
        
        if constexpr ( debugQ )
        {
            TOOLS_LOGDUMP(ptr);
        }
        
        if constexpr( SameQ<Int,Int64> )
        {
            if constexpr( SameQ<Scal,Real64> )
            {
                umfpack_dl_free_numeric(&ptr);
            }
            else if constexpr( SameQ<Scal,Complex64> )
            {
                umfpack_zl_free_numeric(&ptr);
            }
        }
        else // if constexpr( SameQ<Int,Int32> )
        {
            if constexpr( SameQ<Scal,Real64> )
            {
                umfpack_di_free_numeric(&ptr);
            }
            else if constexpr( SameQ<Scal,Complex64> )
            {
                umfpack_zi_free_numeric(&ptr);
            }
        }
        
        ptr = nullptr;
        
        if constexpr ( debugQ )
        {
            TOOLS_LOGDUMP(ptr);
        }
    }
    
    bool ReadyQ() const
    {
        return readyQ;
    }
    
    int Status() const
    {
        return status;
    }
    
    std::string_view StatusMessage() const
    {
        return StatusMessage(status);
    }
    
    static std::string_view StatusMessage( int status_ )
    {
        switch(status_)
        {
            case UMFPACK_OK:
            {
                return "Numeric factorization was successful.";
            }
            case UMFPACK_WARNING_singular_matrix:
            {
                return "Numeric factorization was successful, but the matrix is singular.";
            }
            case UMFPACK_ERROR_out_of_memory:
            {
                return "Insufficient memory to complete the numeric factorization.";
            }
            case UMFPACK_ERROR_argument_missing:
            {
                return "One or more required arguments are missing.";
            }
            case UMFPACK_ERROR_invalid_Symbolic_object:
            {
                return "Symbolic object provided as input is invalid.";
            }
            case UMFPACK_ERROR_different_pattern:
            {
                return "The sparsity pattern has changed since the call to `SymbolicFactorization`.";
            }
            default:
            {
                return "Unknown error code.";
            }
        }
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
        return ct_string("UMFPACK<") + TypeName<Scal> + ">Numeric";
    }
};
