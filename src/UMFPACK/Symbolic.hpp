class Symbolic
{
public:
    
    friend class Numeric;
    friend class UMFPACK;
    
private:
    
    void * ptr  = nullptr;
    int  status = - 1;
    bool readyQ = false;
    
    static constexpr Real * null = nullptr;
public:
    
    Symbolic() = default;
    
    Symbolic(
        const Int m, const Int n, cptr<Int> Ap, cptr<Int> Ai,
        cref<Control_T> control
    )
    :   ptr      { nullptr   }
    ,   status   { -1        }
    ,   readyQ   { false     }
    {
        TOOLS_PTIMER(timer,MethodName("Symbolic") );
        
        if constexpr ( debugQ )
        {
            TOOLS_LOGDUMP(ptr);
        }
        
        if constexpr( SameQ<Int,Int64> )
        {
            if constexpr( SameQ<Scal,Real64> )
            {
                status = umfpack_dl_symbolic(m,n,Ap,Ai,null,&ptr,&control[0],null);
            }
            else if constexpr( SameQ<Scal,Complex64> )
            {
                status = umfpack_zl_symbolic(m,n,Ap,Ai,null,null,&ptr,&control[0],null);
            }
        }
        else if constexpr( SameQ<Int,Int32> )
        {
            if constexpr( SameQ<Scal,Real64> )
            {
                status = umfpack_di_symbolic(m,n,Ap,Ai,null,&ptr,&control[0],null);
            }
            else if constexpr( SameQ<Scal,Complex64> )
            {
                status = umfpack_zi_symbolic(m,n,Ap,Ai,null,null,&ptr,&control[0],null);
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
            Msgr::eprint("Symbolic", "Returned error code is ", status, ". Message: ", StatusMessage());
            readyQ = false;
            return;
        }
        
        readyQ = true;
    }
    
    Symbolic (const Symbolic &) = delete;
    Symbolic & operator= (const Symbolic &) = delete;
    
    friend void swap ( Symbolic & A, Symbolic & B )  noexcept
    {
        if( &A == &B ) { return; }
        std::swap(A.ptr    , B.ptr     );
        std::swap(A.status , B.status  );
        std::swap(A.readyQ , B.readyQ  );
    }
    
    Symbolic( Symbolic && other )  noexcept
    {
        swap(*this,other);
    }
    
    Symbolic & operator=( Symbolic && other ) noexcept
    {
        swap(*this,other);
        
        return *this;
    }

    
    ~Symbolic()
    {
        TOOLS_PTIMER(timer,MethodName("~Symbolic") );
        
        if( ptr == nullptr ) { return; }
        
        if constexpr ( debugQ )
        {
            TOOLS_LOGDUMP(ptr);
        }
        
        if constexpr( SameQ<Int,Int64> )
        {
            if constexpr( SameQ<Scal,Real64> )
            {
                umfpack_dl_free_symbolic(&ptr);
            }
            else if constexpr( SameQ<Scal,Complex64> )
            {
                umfpack_zl_free_symbolic(&ptr);
            }
        }
        else // if constexpr( SameQ<Int,Int32> )
        {
            if constexpr( SameQ<Scal,Real64> )
            {
                umfpack_di_free_symbolic(&ptr);
            }
            else if constexpr( SameQ<Scal,Complex64> )
            {
                umfpack_zi_free_symbolic(&ptr);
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
                return "Symbolic factorization was successful.";
            }
            case UMFPACK_ERROR_n_nonpositive:
            {
                return "Size of matrix is less than zero.";
            }
            case UMFPACK_ERROR_invalid_matrix:
            {
                return "One of the following issues: number of entries in the matrix is negative, first row pointer is nonzero, a column has a negative number of entries, a row index is out of bounds, or the columns of input matrix were jumbled (unsorted columns or duplicate entries).";
            }
            case UMFPACK_ERROR_out_of_memory:
            {
                return "Insufficient memory to perform the symbolic analysis.";
            }
            case UMFPACK_ERROR_argument_missing:
            {
                return "One or more required arguments is missing.";
            }
            case UMFPACK_ERROR_internal_error:
            {
                return "Something very serious went wrong. This is a bug. Please contact the author (DrTimothyAldenDavis@gmail.com).";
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
        return ct_string("UMFPACK<") + TypeName<Scal> + ">Symbolic";
    }
};
