#pragma once

namespace Tensors
{
    template<typename T, IntQ I> class RaggedList;
    template<IntQ I> class StringList;
    
    /*!@brief A dynamically growing wrapper for `Tensor1` that allows pushing of several elements at once.*/
    template<typename T_0, IntQ Int>
    class alignas(ObjectAlignment) Aggregator final
    {
    public:

        using Class_T = Aggregator;
        using Container_0_T = Tensor1<T_0,Int>;
        
        template<typename T, IntQ I>
        friend class RaggedList;
        
        template<IntQ I>
        friend class StringList;
        
    private:

        mutable Container_0_T container_0;
        
        mutable Int current_size   = 0;
        mutable Int capacity       = 0;
        
        Int thread_count = 1;
        
    public:

        /*!@brief Create an empty container with enough storage capacity for `n` elements.*/
        explicit Aggregator( IntQ auto n )
        :   container_0  { int_cast<Int>(Ramp(n)) }
        ,   current_size { Int{0}                 }
        ,   capacity     { container_0.Size()     }
        ,   thread_count { Int{1}                 }
        {}
        
        /*!@brief Create an empty container with enough storage capacity for `n` elements.
         *
         * Setting `thread_count` higher than 1 can speed up copy operations -- but only if sufficiently many threads are free and only if there is sufficient RAM bandwidth.
         * Better set `thread_count = 1` if you want to use more than one `Aggregator` at a time.
         *
         */
        explicit Aggregator( IntQ auto n, IntQ auto thread_count_ )
        :   container_0  { Max(Int{1},int_cast<Int>(n))    }
        ,   current_size { Int{0}                          }
        ,   capacity     { container_0.Size()              }
        ,   thread_count { int_cast<Int>(thread_count_)    }
        {}

        Aggregator() = default;
        ~Aggregator() = default;

        /*!@brief Return current size of container, i.e., number of elements that are currently contained in it.*/
        Int Size() const
        {
            return current_size;
        }
        
        /*!@brief Set current size to `0`. No reallocation happens.*/
        void Clear()
        {
            current_size = Int{0};
        }

        /*!@brief Push one element to the internal buffer.*/
        TOOLS_FORCE_INLINE void Push( cref<T_0> a )
        {
            if( current_size >= capacity ) { Expand(); }
            container_0[current_size] = a;
            ++current_size;
        }
        
        /*!@brief Push one element to the internal buffer.*/
        TOOLS_FORCE_INLINE void Push( T_0 && a )
        {
            if( current_size >= capacity ) { Expand(); }
            container_0[current_size] = std::move(a);
            ++current_size;
        }
        
        /*!@brief Convert an element and push it to the internal buffer.*/
        template<typename S>
        TOOLS_FORCE_INLINE void ConvertPush( cref<S> a )
        {
            Push( static_cast<S>(a) ); // uses Push( T_0 && a )
        }

        
        /*!@brief Push several elements to the internal buffer.*/
        TOOLS_FORCE_INLINE void Push( cptr<T_0> a, const Int n )
        {
            ConvertPush(a,n);
        }
        
        /*!@brief Convert several elements and push them to the internal buffer.*/
        template<typename S>
        TOOLS_FORCE_INLINE void ConvertPush( cptr<S> a, const Int n )
        {
            Size_T n_ = ToSize_T(n);
            Size_T new_size_  = static_cast<Size_T>(current_size) + n_;
            Size_T capacity_ = ToSize_T(capacity);
            
            if( new_size_ >= capacity_ )
            {
                // TODO: Add abort if `new_size` or `(3 * capacity) / 2` does not fit into `Int`.
                RequireCapacity(Max(
                        int_cast<Int>(new_size_),
                        int_cast<Int>((Size_T{3} * capacity_)/Size_T{2})
                ));
            }

            // Copy does the conversion automatically.
            copy_buffer( a, &container_0[current_size], n_ );
            current_size = int_cast<Int>(new_size_);
        }
        
        /*!@brief Pop the last `n` elements pushed.*/
        TOOLS_FORCE_INLINE void Pop( const Int n )
        {
            if( current_size >= n )
            {
                current_size -= n;
            }
            else
            {
                Msgr::wprint("Pop", "Attempted to pop ", n, " elements although only ", current_size, " elements are present. Emptying container.");
                
                Clear();
            }
        }
        
        /*!@brief Shrink the internal `Tensor1` container to fit its contents, then release it to the outside world.*/
        Container_0_T Disband()
        {
            ShrinkToFit();
            return std::move(container_0);
        }
        
        /*!@brief Messing around with this can be dangerous. Do this only if you know what you are doing.*/
        mptr<T_0> data()
        {
            return container_0.data();
        }
        
        cptr<T_0> data() const
        {
            return container_0.data();
        }

        mptr<T_0> begin()
        {
            return container_0.data();
        }
        
        cptr<T_0> begin() const
        {
            return container_0.data();
        }

        mptr<T_0> end()
        {
            return &container_0.data()[current_size];
        }
        
        cptr<T_0> end() const
        {
            return &container_0.data()[current_size];
        }
        
//        /*!@brief Messing around with this can be dangerous. Do this only if you know what you are doing.*/
//        Container_0_T & Container()
//        {
//            return container_0;
//        }
        
        const Container_0_T & Container() const
        {
            return container_0;
        }
        
        
        template<typename S>
        void Write( S * target ) const
        {
            copy_buffer( container_0.data(), target, current_size, thread_count );
        }
        

    public:

        /*!@brief Return current capacity of container.*/
        Int Capacity() const
        {
            return capacity;
        }
        
        /*!@brief Make sure that the container has enough storage for `new_capacity` entries. Beware that this may invalidate references and pointers into the storage.*/
        void RequireCapacity( const Int new_capacity ) const
        {
            if( new_capacity > capacity)
            {
                SetCapacity( new_capacity );
            }
        }
        
        /*!@brief Change capacity of the container to match its current size. Beware that this may invalidate references and pointers into the storage.*/
        void ShrinkToFit()
        {
            if( capacity > current_size )
            {
                SetCapacity(current_size);
            }
        }
        
        /*!@brief Set container's capacity to exactly `new_capacity`. Beware that this may invalidate references and pointers into the storage.*/
        void SetCapacity( const Int new_capacity ) const
        {
            TOOLS_PTIMER(timer,MethodName("SetCapacity"));
            
#ifdef TENSORS_ALLOCATION_LOGS
            TOOLS_LOGDUMP(capacity);
            TOOLS_LOGDUMP(new_capacity);
#endif
            
            Container_0_T new_container_0 (new_capacity);
            
            const Int s = Min( capacity, new_capacity );
            
            std::move(
                container_0.data(),
                container_0.data(s),
                new_container_0.data()
            );
            
            using std::swap;
            swap( container_0, new_container_0 );
            
            capacity = new_capacity;
        }

        /*!@brief Access the `i`-th element in the internal container. Beware that reference may be invalidated by any push or resize operation.*/
        TOOLS_FORCE_INLINE T_0 & operator[]( const Int i )
        {
            return container_0[i];
        }
        
        /*!@brief Access the `i`-th element in the internal container. Beware that reference may be invalidated by any push or resize operation.*/
        TOOLS_FORCE_INLINE const T_0 & operator[]( const Int i ) const
        {
            return container_0[i];
        }
        
        /*!@brief Return the number of bytes allocated for the internal container.*/
        Size_T AllocatedByteCount() const
        {
            return container_0.AllocatedByteCount();
        }
        
        
    protected:
        
        void Expand()
        {
            SetCapacity(
                (capacity <= Int{2}) ? Int{4} : int_cast<Int>((Size_T{3} * ToSize_T(capacity))/Size_T{2})
            );
        }
        
        
    public:
        
        inline friend std::string ToString( cref<Aggregator> A )
        {
            return OutString::FromVector( A.data(), A.Size() );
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
            return ct_string("Aggregator<") + TypeName<T_0> + "," + TypeName<Int> + ">";
        }
    };
    
    
#ifdef LTEMPLATE_H
        
    template<
        typename T, IntQ Int,
        class = typename std::enable_if_t<mma::HasTypeQ<T>>
    >
    inline mma::TensorRef<mma::Type<T>> to_MTensorRef( cref<Aggregator<T,Int>> agg )
    {
        mint d = agg.Size();
        auto A = mma::makeTensor<mma::Type<T>>( mint(1), &d );
        agg.Write( A.data() );
        
        return A;
    }
    
#endif
    
} // namespace Tensors
